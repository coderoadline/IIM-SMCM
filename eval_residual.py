"""Paired evidence with a soft support-subspace penalty and matched controls."""
import argparse
import os
from pathlib import Path

import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from eval_paired import SingleView, evaluate


class SupportResidual:
    def __init__(self, trainer, model, shot):
        train_set = SingleView(trainer.train_loader_x.dataset)
        train_set.transform = trainer.test_loader.dataset.transform
        loader = DataLoader(train_set, batch_size=128, num_workers=6, shuffle=False)
        vectors, labels = [], []
        for images, targets in loader:
            global_features, _ = model.zs_clip_model.visual(images.cuda().type(model.dtype))
            vectors.append(normalize(global_features))
            labels.append(targets)
        vectors = torch.cat(vectors)
        labels = torch.cat(labels).cuda()
        self.classes = trainer.num_classes
        expected = labels.new_full((self.classes,), shot)
        if not torch.equal(labels.bincount(minlength=self.classes), expected):
            raise ValueError('Unexpected support counts')
        sums = vectors.new_zeros(self.classes, vectors.shape[1]).index_add_(0, labels, vectors)
        prototypes = normalize(sums)
        self.mean = prototypes.mean(0)
        centered = normalize(prototypes - self.mean)
        kernel = centered.T @ centered / self.classes
        eig, self.axes = torch.linalg.eigh(kernel)
        self.weights = eig / (eig + eig.mean())
        # Preserve eigenvalues but destroy the relation to visual feature coordinates.
        generator = torch.Generator().manual_seed(2026)
        random = torch.randn(kernel.shape, generator=generator)
        self.random_axes = torch.linalg.qr(random).Q.to(self.axes)
        print('Training support verified', len(vectors), 'effective dimension',
              self.weights.sum().item(), flush=True)

    def __call__(self, features, scores):
        energy = ((features @ self.axes).square() * self.weights).sum(1)
        random = ((features @ self.random_axes).square() * self.weights).sum(1)
        shared = features @ self.mean
        base = scores['pair_only']
        penalty = energy / (4 * self.classes)
        return {
            'repo_S': scores['repo_S'],
            'paper_S': scores['paper_S'],
            'paired_reference': scores['paired_reference'],
            'pair_only': base,
            'repo_paired': scores['repo_paired'],
            'support_residual': base - penalty,
            'repo_residual': scores['repo_S'] - penalty,
            'no_negative_residual': scores['repo_paired'] - penalty,
            'random_axes': base - random / (4 * self.classes),
            'mean_only': base - shared / (4 * self.classes),
            'energy_only': -energy,
            'half_penalty': base - penalty / 2,
            'double_penalty': base - 2 * penalty,
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shot', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--matched-resize', action='store_true',
                        help='Apply the ImageNet test transform to the OOD sets too')
    args = parser.parse_args()
    args.root = os.environ['MY_DATA']
    args.batch_size = 100
    args.in_dataset = 'imagenet'
    evaluate(args, SupportResidual)
