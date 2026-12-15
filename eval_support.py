"""Add visual support evidence to saved paired scores in deterministic loader order."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from eval_paired import (SIZES, SingleView, build_trainer, config, set_ood_loader_ImageNet,
                         text_banks, check_visual, write_metrics)


@torch.no_grad()
def encode(model, loader, text, check=None):
    features, labels = [], []
    for step, (images, targets) in enumerate(loader):
        global_vector, _ = model.zs_clip_model.visual(images.cuda().type(model.dtype))
        features.append(normalize(global_vector))
        labels.append(targets)
        if step % 100 == 0:
            print('batch', step, len(loader), flush=True)
    features = torch.cat(features)
    if check is not None:
        # Original scores are used as a per-image fingerprint of dataset order.
        logits = (model.logit_scale.exp() * features @ text) / 100
        np.testing.assert_allclose(logits.softmax(1).amax(1).cpu().numpy(), check,
                                   rtol=1e-6, atol=2e-9)
    return features, torch.cat(labels).cuda()


def support_scores(features, prototypes, text, base):
    # Center separately in each modality. Each category has the same weight.
    visual = features @ prototypes.T
    semantic = features @ text
    visual_centered = visual - visual.mean(1, keepdim=True)
    semantic_centered = semantic - semantic.mean(1, keepdim=True)
    visual_peak = visual_centered.amax(1)
    shared = visual.mean(1)
    aligned = (visual_centered * semantic_centered).sum(1) / (
        semantic_centered.norm(dim=1).clamp_min(1e-8))
    # RMS-scale the cross-modal projection back to single-class units.
    aligned = aligned / prototypes.shape[0] ** 0.5
    anchor = normalize(prototypes.mean(0), dim=0)
    affinity = features @ anchor
    center = normalize(prototypes - prototypes.mean(0))
    residual = normalize(features - prototypes.mean(0)) @ center.T
    similarity = residual.topk(5, dim=1).values.mean(1)
    kernel = center.T @ center / len(center)
    eig, vectors = torch.linalg.eigh(kernel)
    weights = eig / (eig + eig.mean())
    energy = ((features @ vectors).square() * weights).sum(1)
    result = {'pair_only': base}
    evidence = {'shared': shared, 'affinity': affinity, 'visual_peak': visual_peak,
                'nearest': visual.amax(1), 'residual_knn': similarity,
                'alignment': aligned, 'energy': energy}
    for name, value in evidence.items():
        result[name] = value
        result['pair_' + name] = base + value / len(prototypes)
    return {key: value.cpu().numpy() for key, value in result.items()}


@torch.no_grad()
def evaluate(args):
    trainer = build_trainer(config(args))
    directory = (args.models / f'common_{args.shot}shots' /
                 'numneg300_topk50_lamda5_div0.5' / f'seed{args.seed}_all')
    trainer.load_model(str(directory), epoch=50)
    model = trainer.model.eval()
    check_visual(model)
    text = text_banks(model)['fixed']
    train_set = SingleView(trainer.train_loader_x.dataset)
    train_set.transform = trainer.test_loader.dataset.transform
    train = DataLoader(train_set, batch_size=128, num_workers=6, shuffle=False)
    support, labels = encode(model, train, text)
    classes = text.shape[1]
    assert torch.equal(labels.bincount(minlength=classes), labels.new_full((classes,), args.shot))
    prototypes = normalize(support.new_zeros(classes, support.shape[1]).index_add_(0, labels, support))
    print('Training support verified', len(support), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    all_scores = {}
    for dataset, size in SIZES.items():
        original = (trainer.test_loader if dataset == 'imagenet'
                    else set_ood_loader_ImageNet(args, dataset))
        source = SingleView(original.dataset) if dataset == 'imagenet' else original.dataset
        loader = DataLoader(source, batch_size=original.batch_size, num_workers=6, shuffle=False)
        with np.load(args.scores / f'{dataset}.npz') as saved:
            base = torch.from_numpy(saved['pair_only']).cuda()
            fingerprint = saved['pair_only'] - saved['local_only']
        assert len(source) == len(base) == size
        features, _ = encode(model, loader, text, fingerprint)
        print('Verified order', dataset, len(features), flush=True)
        values = support_scores(features, prototypes, text, base)
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError(dataset)
        all_scores[dataset] = values
        np.savez(args.output / f'{dataset}.npz', **values)
        if dataset != 'imagenet':
            write_metrics(args.output, all_scores)
    print('Completed', args.shot, args.seed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shot', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.root = os.environ['MY_DATA']
    args.batch_size = 100
    args.in_dataset = 'imagenet'
    evaluate(args)
