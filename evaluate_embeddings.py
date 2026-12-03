# Acoustic organization: do acoustically similar recordings end up near one another?
# Semantic organization: do the resulting acoustic groups correspond to meaningful biological or acoustic concepts?
# Zero-shot transfer: can the model assign previously unseen recordings to previously unseen sound descriptions?
from pathlib import Path
import numpy as np
from tqdm import tqdm
import pandas as pd
import sklearn

import umap


from utils import load_config, Cfg
from explore_embeddings import load_embeddings


def cluster_embeddings(embeddings, clu): 
    if clu['method'] == 'hdbscan':
        clusterer = sklearn.cluster.HDBSCAN(min_cluster_size=clu['min_cluster_size'], min_samples=clu['min_samples'], cluster_selection_epsilon=clu['epsilon']) 
    else: 
        print('this method is not yet implemented, for the moment only hbscan')

    clusters = clusterer.fit_predict(embeddings)
    return clusters


def obtain_metrics(labels_true, labels_pred):
    labels_pred = labels_pred[~labels_true.isna()]
    labels_true = labels_true[~labels_true.isna()]
    ars = sklearn.metrics.adjusted_rand_score(labels_true, labels_pred)
    homogeneity, completeness, v_measure = sklearn.metrics.homogeneity_completeness_v_measure(labels_true, labels_pred, beta=1.0)
    nmi = sklearn.metrics.normalized_mutual_info_score(labels_true, labels_pred, average_method='arithmetic')

    return [ars, homogeneity, completeness, v_measure, nmi]


def main():
    cfg_path = Path('./embeddings_config.yaml').expanduser().resolve()
    raw = load_config(cfg_path)
    c = Cfg(raw)
    data, emb, clu = (c[k] for k in ['data', 'embeddings', 'cluster'])

    results = []
    for model_name in emb['model_list']:
        audio_embeddings_storage = Path(emb['output_dir']).joinpath(model_name, 'audio')
        df = load_embeddings(data, audio_embeddings_storage, sources=data['source_evaluation'])
        df['cluster'] = cluster_embeddings(np.array(df['audio_embedding'].to_list()), clu)
        for evaluate_by in emb['evaluate_by']:
            metrics = obtain_metrics(df[evaluate_by], df.cluster)
            results.append(metrics + [model_name, evaluate_by])

    results_df = pd.DataFrame(results, columns=['ars', 'homogeneity', 'completeness', 'v_measure', 'nmi', 'model_name', 'evaluated_by'])
    results_df.to_csv(Path(emb['output_dir']).joinpath('embeddings_eval.csv'))


if __name__ == "__main__":
    main()