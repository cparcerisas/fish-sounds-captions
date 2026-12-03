import yaml
from pathlib import Path
import json
from collections import Counter


# --------------------------------------------------------------------------------------
# Strict config access: every parameter must be present in the config file
# --------------------------------------------------------------------------------------
class Cfg:
    def __init__(self, d, path=''):
        self._d, self._p = d, path

    def __getitem__(self, key):
        if not isinstance(self._d, dict) or key not in self._d:
            raise SystemExit(f'config error: missing parameter {self._p}{key}')
        v = self._d[key]
        return Cfg(v, f'{self._p}{key}.') if isinstance(v, dict) else v


def load_config(path: Path) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f)
    
    return config


# --------------------------------------------------------------------------------------
# Data helpers (no torch needed)
# --------------------------------------------------------------------------------------
def select_rows(manifest, d, sources):
    """Keep sounds with captions, an existing audio file, and a duration within max_audio_s."""
    kept, skipped = [], Counter()
    for line in open(Path(manifest).expanduser(), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        dur = (r.get("extra") or {}).get("file_duration_s")
        if r.get("source") in sources:
            if len(r.get("captions") or []) < 1:
                skipped["no captions"] += 1
            elif not Path(r["audio_path"]).is_file():
                skipped["audio file missing"] += 1
            elif dur is not None and dur > d["max_audio_s"]:
                skipped["longer than max_audio_s"] += 1
            else:
                kept.append(r)
    return kept, dict(skipped)