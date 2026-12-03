import os
from pathlib import Path
import open_clip
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from open_clip.audio.io import load_audio
from utils import load_config, Cfg, select_rows

    

def main():
    cfg_path = Path('./train_config.yaml').expanduser().resolve()
    raw = load_config(cfg_path)
    c = Cfg(raw)
    data, emb, clap2 = (c[k] for k in ["data", "embeddings", "clap2"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    hub = clap2["model_id"]                                   

    model, preprocess = open_clip.create_model_from_pretrained(hub)
    if emb['path_to_weights'] is not None:
        ck = torch.load(emb['path_to_weights'], map_location=device)
        model.load_state_dict(ck["model"])                     # fine-tuned weights replace the pretrained ones
    else: 
        print('using pre-trained weights')
    
    model.eval().to(device)                                
    tokenizer = open_clip.get_tokenizer(hub)
    transform = preprocess()                              

    audio_embeddings_storage = Path(emb['output_dir']).joinpath(emb['model_name'], 'audio')
    text_embeddings_storage = Path(emb['output_dir']).joinpath(emb['model_name'], 'captions')

    rows, _ = select_rows(data["manifest"], data)

    if not Path(emb['output_dir']).joinpath(emb['model_name']).exists(): 
        os.mkdir(Path(emb['output_dir']).joinpath(emb['model_name']))
        os.mkdir(Path(emb['output_dir']).joinpath(emb['model_name'], 'audio'))
        os.mkdir(Path(emb['output_dir']).joinpath(emb['model_name'], 'captions'))

    audio_embeddings_storage = Path(emb['output_dir']).joinpath(emb['model_name'], 'audio')
    text_embeddings_storage = Path(emb['output_dir']).joinpath(emb['model_name'], 'captions')

    with torch.no_grad():
        for row in tqdm(rows): 
            caps = row["captions"]

            audio_list = [row['audio_path']]
            items = [transform(load_audio(f)) for f in audio_list]
            audio = {k: pad_sequence([x[k] for x in items], batch_first=True) for k in items[0]}
            a = model.encode_audio(audio, normalize=True)
            t = model.encode_text(tokenizer(caps).to(device), normalize=True)
            
            np.save(audio_embeddings_storage.joinpath(row['id']), a.cpu().numpy())
            np.save(text_embeddings_storage.joinpath(row['id']), t.cpu().numpy())

            
if __name__ == "__main__":
    main()