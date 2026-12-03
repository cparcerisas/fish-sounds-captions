import numpy as np
import json
from collections import Counter
from pathlib import Path
import numpy as np
from tqdm import tqdm
import pandas as pd

from renumics import spotlight


from train_contrastive_clap import load_config, Cfg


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


def load_embeddings(data, audio_embeddings_storage, sources):
    rows, _ = select_rows(data["manifest"], data, sources)

    # Audio
    embeddings_list = []
    calls_list = []
    for row in tqdm(rows): 
        embedding = np.load(audio_embeddings_storage.joinpath(row['id'] + '.npy'))
        callsdf = pd.DataFrame(row['calls'])
        snippet_row = {}
        snippet_row['n_units'] = callsdf.n_units.mean() if 'n_units' in callsdf.columns else None
        snippet_row['unit_duration_s'] = callsdf.unit_duration_s.mean() if 'unit_duration_s' in callsdf.columns else None
        snippet_row['peak_hz'] = callsdf.peak_hz.mean() if 'peak_hz' in callsdf.columns else None

        snippet_row['n_calls'] = len(callsdf)
        snippet_row['callname'] = callsdf.iloc[0].callname
        snippet_row['location'] = row['location'] if 'location' in row.keys() else None
        snippet_row['species'] = callsdf.iloc[0]['species'] if 'species' in callsdf.columns else None 
        snippet_row['audio_path'] = row['audio_path'] 
        snippet_row['source'] = row['source'] 

        if len(callsdf.callname.unique())>1: 
            print('warning, different calls in snippet')
        calls_list.append(snippet_row)
        embeddings_list.append(embedding[0])
    df = pd.DataFrame(calls_list)
    df['audio_embedding'] = embeddings_list

    return df


def main():
    cfg_path = Path('./embeddings_config.yaml').expanduser().resolve()
    raw = load_config(cfg_path)
    c = Cfg(raw)
    data, emb = (c[k] for k in [ "data", "embeddings"])

    if len(emb['model_list']) > 1:
        print('warning: more than one model selected. For exploring embeddings only one model at a time can be plotted. the first one will be selected') 
    audio_embeddings_storage = Path(emb['output_dir']).joinpath(emb['model_list'][0], 'audio')

    df = load_embeddings(data, audio_embeddings_storage, sources=data['sources'])

    dtype = {"audio_path": spotlight.Audio, 'audio_embedding': spotlight.Embedding}

    spotlight.show(df, port=54428, host='127.0.0.1', dtype=dtype)


if __name__ == "__main__":
    main()
