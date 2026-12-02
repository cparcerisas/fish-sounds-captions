import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
try:
    import comet_ml     
except ModuleNotFoundError: 
    comet_ml = None

import torch
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, Dataset

import open_clip
from open_clip.audio.io import load_audio



class Cfg:
    def __init__(self, d, path=""):
        self.d, self.path = d, path

    def __getitem__(self, key):
        if key not in self.d:
            raise SystemExit(f"config error: missing parameter '{self.path}{key}'")
        v = self.d[key]
        return Cfg(v, f"{self.path}{key}.") if isinstance(v, dict) else v


def load_config(path):
    text = Path(path).read_text(encoding="utf-8")
    return yaml.safe_load(text)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


# --------------------------------------------------------------------------------------
# Data helpers (no torch needed)
# --------------------------------------------------------------------------------------
def select_rows(manifest, d):
    """Keep sounds with captions, an existing audio file, and a duration within max_audio_s."""
    kept, skipped = [], Counter()
    for line in open(Path(manifest).expanduser(), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        dur = (r.get("extra") or {}).get("file_duration_s")
        if len(r.get("captions") or []) < 1:
            skipped["no captions"] += 1
        elif not Path(r["audio_path"]).is_file():
            skipped["audio file missing"] += 1
        elif dur is not None and dur > d["max_audio_s"]:
            skipped["longer than max_audio_s"] += 1
        else:
            kept.append(r)
    return kept, dict(skipped)


def group_ids(rows, keys):
    """Same value(s) of `keys` -> same id. A sound missing a key is its own group (negative id)."""
    ids, table = [], {}
    for i, r in enumerate(rows):
        vals = [r.get(k) for k in keys]
        ids.append(-(i + 1) if not keys or any(v in (None, "") for v in vals)
                   else table.setdefault(tuple(str(v).lower() for v in vals), len(table)))
    return np.array(ids, dtype=np.int64)


def negative_mask(groups, cap_ids, mask_groups, mask_captions):
    """[B,B] bool, True = pair (i, j) must NOT be a negative. The diagonal (true pair) is never masked."""
    m = np.zeros((len(groups),) * 2, bool)
    if mask_groups:
        m |= groups[:, None] == groups[None, :]
    if mask_captions:
        m |= cap_ids[:, None] == cap_ids[None, :]
    np.fill_diagonal(m, False)
    return m


# ---------------------------------------------------------------------------------- data loading
class SoundDSTraining(Dataset):
    def __init__(self, rows, transform, seed, groups): 
        self.rows = rows
        self.transform = transform
        self.seed = seed
        self.groups = groups
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        audio = {k: torch.as_tensor(v) for k, v in self.transform(load_audio(self.rows[i]["audio_path"])).items()}
        caps = self.rows[i]["captions"]
        cap = random.Random(f"{self.seed}:{self.epoch}:{i}").choice(caps)   # a different caption each epoch
        return audio, cap, int(self.groups[i])

def collate(items):
    batch = {}
    for k in items[0][0]:
        ts = [it[0][k] for it in items]
        if all(t.shape == ts[0].shape for t in ts):
            batch[k] = torch.stack(ts)
        else:                                          # variable length: zero-pad the token axis (= not valid)
            assert all(t.dim() > 0 and t.shape[1:] == ts[0].shape[1:] for t in ts), f"cannot pad '{k}'"
            padded = torch.zeros((len(ts), max(len(t) for t in ts), *ts[0].shape[1:]), dtype=ts[0].dtype)
            for i, t in enumerate(ts):
                padded[i, :len(t)] = t
            batch[k] = padded
    caps = [it[1] for it in items]
    table = {}
    cap_ids = np.array([table.setdefault(x.strip().lower(), len(table)) for x in caps])
    return batch, caps, cap_ids, np.array([it[2] for it in items])


def loader(epoch, ds, seed, bs, tr):
    ds.epoch = epoch
    g = torch.Generator().manual_seed(seed * 100003 + epoch)
    return DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, generator=g,
                        num_workers=int(tr["num_workers"]), collate_fn=collate)
    
# --------------------------------------------------------------------------------------
def main():

    cfg_path = Path('./train_config.yaml').expanduser().resolve()
    raw = load_config(cfg_path)
    c = Cfg(raw)
    run, data, model_c, loss_c, tr, comet_c = (c[k] for k in ["run", "data", "clap2", "loss", "train", "comet"])
    train_mode = run["mode"] == "train"

    experiment = None
    if train_mode and comet_c["enabled"]:  
        if comet_ml is not None:                             
            experiment = comet_ml.Experiment(
                project_name=comet_c["project_name"], workspace=comet_c["workspace"],   # api key: COMET_API_KEY
                auto_param_logging=False, auto_metric_logging=False, auto_output_logging=False,
                log_graph=False, log_code=False)
            if comet_c["experiment_name"]:
                experiment.set_name(comet_c["experiment_name"])
            experiment.add_tags(list(comet_c["tags"]))

    seed = int(run["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if run["device"] == "auto" else run["device"])
    amp = tr["bf16"] and device.type == "cuda"
    out = Path(run["output_dir"]).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg_path, out / f"config_used{cfg_path.suffix}")

    # ---------------------------------------------------------------------------------- data
    rows, skipped = select_rows(data["manifest"], data)
    groups = group_ids(rows, list(data["group_keys"]))
    n_groups = len({g for g in groups if g >= 0})
    print(f"{len(rows)} sounds used, skipped: {skipped or 'none'}; {n_groups} groups by {list(data['group_keys'])}")
    bs = int(tr["batch_size"])
    if len(rows) < bs:
        raise SystemExit(f"only {len(rows)} usable sounds for batch_size {bs}")
    if loss_c["mask_same_group"] and n_groups < 2 and (groups >= 0).all():
        raise SystemExit("all sounds are in ONE group: masking would remove every negative. Change data.group_keys.")

    # ---------------------------------------------------------------------------------- model
    hub = model_c["model_id"]
    model, preprocess = open_clip.create_model_from_pretrained(hub)
    tokenizer = open_clip.get_tokenizer(hub)
    transform = preprocess()                               # as in the CLAP2 README: preprocess()(load_audio(path))
    for need in ("encode_audio", "encode_text", "logit_scale"):
        if not hasattr(model, need):
            raise SystemExit(f"this open_clip model has no '{need}': check the open_clip version / clap2.model_id")
    if model_c["grad_checkpointing"] and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    model.to(device)
    patterns = [s.lower() for s in model_c["freeze_patterns"]]
    for n, p in model.named_parameters():
        if any(s in n.lower() for s in patterns):
            p.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"{hub}: {n_train / 1e6:.1f}M of {n_all / 1e6:.1f}M parameters trainable; top-level modules: "
          f"{[n for n, _ in model.named_children()]}")

    ds = SoundDSTraining(rows, transform, seed, groups)

    # ---------------------------------------------------------------------------------- optimiser, loss
    model.logit_scale.requires_grad_(bool(loss_c["learn_logit_scale"]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.ndim >= 2], "weight_decay": float(tr["weight_decay"])},
         {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}],       # norms, biases, logit scale
        lr=float(tr["lr"]), betas=(0.9, 0.98))
    steps_per_epoch = len(rows) // bs
    total, warmup, lr0 = steps_per_epoch * int(tr["epochs"]), int(tr["warmup_steps"]), float(tr["lr"])

    def set_lr(step):
        f = (step + 1) / max(1, warmup) if step < warmup else \
            0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
        for g in opt.param_groups:
            g["lr"] = lr0 * f
        return lr0 * f

    def step_fn(batch):
        audio, caps, cap_ids, grp = batch
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            a = model.encode_audio({k: v.to(device) for k, v in audio.items()}, normalize=True)
            t = model.encode_text(tokenizer(caps).to(device), normalize=True)
        mask = torch.from_numpy(negative_mask(grp, cap_ids, loss_c["mask_same_group"],
                                              loss_c["mask_identical_captions"])).to(device)
        scale = model.logit_scale.float().clamp(max=math.log(float(loss_c["max_logit_scale"]))).exp()
        logits = ((a.float() @ t.float().T) * scale).masked_fill(mask, float("-inf"))
        y = torch.arange(len(a), device=device)
        loss = 0.5 * (Fn.cross_entropy(logits, y) + Fn.cross_entropy(logits.T, y))
        return loss, {"loss": loss.item(), "audio_to_text_acc": (logits.argmax(1) == y).float().mean().item(),
                      "text_to_audio_acc": (logits.argmax(0) == y).float().mean().item(), "logit_scale": scale.item()}

    # ---------------------------------------------------------------------------------- check mode
    if not train_mode:
        model.train()
        batch = next(iter(loader(0, ds, seed, bs, tr)))
        print("batch audio entries:", {k: tuple(v.shape) for k, v in batch[0].items()})
        print("example captions:", batch[1][:3])
        loss, m = step_fn(batch)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, float("inf"))
        print(f"one step ok. pretrained model on this batch: {m}  grad_norm={float(gn):.3g}")
        print(f"steps/epoch={steps_per_epoch}, total steps={total}. Set run.mode: train to start.")
        return

    # ---------------------------------------------------------------------------------- training (+ Comet)
    if experiment:
        experiment.log_parameters(flatten(raw))
        experiment.log_parameters({"n_sounds": len(rows), "n_groups": n_groups, "n_trainable_params": n_train,
                                   "steps_per_epoch": steps_per_epoch, "total_steps": total})
        experiment.log_asset(str(cfg_path), file_name="config.yaml")
        experiment.log_text("\n".join(c for r in rows[:20] for c in r["captions"][:2]), metadata={"what": "sample captions"})

    log, step, t0 = open(out / "train_log.jsonl", "a"), 0, time.time()
    for epoch in range(int(tr["epochs"])):
        model.train()
        window, epoch_all = [], []
        for batch in loader(epoch, ds, seed, bs, tr):
            lr = set_lr(step)
            opt.zero_grad(set_to_none=True)
            loss, m = step_fn(batch)
            loss.backward()
            m["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, float(tr["grad_clip"]) or float("inf")))
            opt.step()
            step += 1
            window.append(m); epoch_all.append(m)
            if step % int(tr["log_every"]) == 0:
                rec = {k: float(np.mean([w[k] for w in window])) for k in window[0]}
                rec.update(epoch=epoch, step=step, lr=lr, elapsed_s=round(time.time() - t0))
                print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
                if experiment:
                    experiment.log_metrics({f"train/{k}": v for k, v in rec.items() if k not in ("epoch", "step")},
                                           step=step, epoch=epoch)
                window = []
        if experiment:
            experiment.log_metrics({f"epoch/{k}": float(np.mean([e[k] for e in epoch_all])) for k in epoch_all[0]},
                                   step=step, epoch=epoch)
        if (epoch + 1) % int(tr["save_every_epochs"]) == 0 or epoch + 1 == int(tr["epochs"]):
            torch.save({"epoch": epoch, "step": step, "model_id": hub, "model": model.state_dict()},
                       out / f"epoch_{epoch + 1:03d}.pt")
    torch.save({"epoch": int(tr["epochs"]) - 1, "step": step, "model_id": hub, "model": model.state_dict()},
               out / "final.pt")
    if experiment:
        experiment.end()
    print(f"done -> {out}")


if __name__ == "__main__":
    main()