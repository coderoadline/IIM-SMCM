"""Aggregate the three paired runs, validating stored scores against their CSVs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from utils.detection_util import get_measures


def read_seed(folder):
    scores = {}
    with (folder / 'metrics.csv').open() as stream:
        for row in csv.DictReader(stream):
            key = row['score'], row['dataset']
            if key in scores:
                raise ValueError(f'Duplicate result: {key}')
            scores[key] = [float(row[k]) for k in ('fpr95', 'auroc', 'aupr_id')]
    with np.load(folder / 'imagenet.npz') as positive:
        for name in ('iNaturalist', 'SUN', 'places365', 'Texture'):
            with np.load(folder / f'{name}.npz') as negative:
                for method in positive.files:
                    auc, ap, fpr = get_measures(positive[method], negative[method])
                    np.testing.assert_allclose(scores[method, name], np.array([fpr, auc, ap]) * 100)
        for method in positive.files:
            values = [row for (key, name), row in scores.items() if key == method and name != 'Mean']
            np.testing.assert_allclose(scores[method, 'Mean'], np.mean(values, axis=0))
    return scores


def summarize(root):
    seeds = [read_seed(root / f'seed{i}') for i in (1, 2, 3)]
    if any(seed.keys() != seeds[0].keys() for seed in seeds):
        raise ValueError('Score keys differ between seeds')
    with (root / 'summary.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['method', 'dataset', 'seed_or_stat', 'fpr95_pct', 'auroc_pct', 'aupr_id_pct'])
        for key in seeds[0]:
            values = np.array([seed[key] for seed in seeds])
            for index, row in enumerate(values, 1):
                writer.writerow([*key, index, *row])
            avg = values.mean(0)
            std = values.std(0, ddof=1)
            writer.writerow([*key, 'mean', *avg])
            writer.writerow([*key, 'sd', *std])
            if key[1] == 'Mean' or key[0] in ('repo_S', 'paper_S', 'paired_reference'):
                print(*key, *(f'{a:.5f}±{b:.5f}' for a, b in zip(avg[:2], std[:2])))
            if key[0] == 'paired_reference' and key[1] == 'Mean':
                print('Paired seeds', values[:, :2])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path, help='Shot folder containing seed1, seed2 and seed3')
    summarize(parser.parse_args().root)
