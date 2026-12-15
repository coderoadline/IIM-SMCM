"""Paired ImageNet OOD evaluation of frozen IIM checkpoints, in FP32."""
import argparse
import csv
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, Dataset
from dassl.utils import read_image

from eval_ood_detection import setup_cfg, build_trainer, set_ood_loader_ImageNet
from trainers.utils.score_function import S_MCM_Score
from utils.detection_util import get_measures


SIZES = {'imagenet': 50000, 'iNaturalist': 10000, 'SUN': 10000,
         'places365': 10000, 'Texture': 5640}
K = 50


class SingleView(Dataset):
    """The original test wrapper repeats the same deterministic transform 16 times."""
    def __init__(self, dataset):
        self.samples = dataset.data_source
        self.transform = dataset.transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return self.transform(read_image(sample.impath)), sample.label


def top_mean(values):
    return values.flatten(1).topk(K, dim=1).values.mean(1)


def spatial(weights):
    patches, classes = weights.shape[1:]
    return weights / weights.sum(1, keepdim=True) * (patches / classes)


def pair_score(global_score, forward, backward):
    # The geometric mean rewards support for the same patch and class.
    return global_score + 2 * top_mean((forward * backward).sqrt())


def pairing_controls(g, forward, backward):
    # Pairing by rank preserves the two marginal top-k sets and ignores location.
    a = forward.flatten(1).topk(K, dim=1).values
    b = backward.flatten(1).topk(K, dim=1).values
    return {
        'rank_geometric': g + 2 * (a * b).sqrt().mean(1),
        'paired_arithmetic': g + top_mean(forward + backward),
    }


def score_batch(global_logits, local, negative, controls, permutation):
    """All scores increase with ID confidence. Inputs are logits divided by 100."""
    g = global_logits.softmax(-1).amax(1)
    pos = local.exp()
    neg = negative.exp()
    mass = pos.sum(2, keepdim=True)
    neg_mass = neg.sum(2, keepdim=True)
    forward = pos / (mass + neg_mass)
    backward = spatial(pos)
    repo_r = g + top_mean(pos / mass)
    paper_r = g + top_mean(forward)
    # A shared nuisance shift cancels between each class and its local null.
    # The constant negative-bank size cancels under spatial normalization.
    matched = spatial(pos / neg_mass)
    scores = {
        'repo_R': repo_r,
        'repo_S': repo_r + top_mean(backward),
        'paper_R': paper_r,
        'paper_S': paper_r + top_mean(backward),
        'pair_only': pair_score(g, forward, backward),
        'reference_only': paper_r + top_mean(matched),
        'paired_reference': pair_score(g, forward, matched),
        'paired_ID_reference': pair_score(g, forward, spatial(pos / mass)),
        'paired_permuted': pair_score(g, forward, spatial(pos / neg_mass[:, permutation])),
    }
    scores.update(pairing_controls(g, forward, backward))
    scores['repo_paired'] = pair_score(g, pos / mass, backward)
    for name, logits in controls.items():
        weights = logits.exp()
        r = g + top_mean(weights / weights.sum(2, keepdim=True))
        scores[name + '_R'] = r
        scores[name + '_S'] = r + top_mean(spatial(weights))
        scores[name + '_paired'] = pair_score(g, weights / weights.sum(2, keepdim=True),
                                              spatial(weights))
    return scores


def text_banks(model):
    fixed, learned, negative = model.prompt_learner()
    frozen, trained = model.zs_text_encoder, model.text_encoder
    banks = {
        'fixed': frozen(fixed, model.global_tokenized_prompts),
        'learned': trained(learned, model.local_tokenized_prompts),
        'negative': trained(negative, model.neg_tokenized_prompts),
        'context_only': frozen(learned, model.local_tokenized_prompts),
        'projection_only': trained(fixed, model.global_tokenized_prompts),
    }
    return {key: normalize(value).t() for key, value in banks.items()}


def config(args):
    return setup_cfg(argparse.Namespace(
        root=args.root, output_dir=str(args.output), resume='', seed=args.seed,
        trainer='IIM', backbone='', num_neg_prompts=300, top_k=K, T=1.0,
        lambda_value=5, alpha=1.0, dataset_config_file='configs/datasets/imagenet.yaml',
        config_file='configs/trainers/IIM/common.yaml',
        opts=['DATASET.NUM_SHOTS', str(args.shot), 'DATASET.SUBSAMPLE_CLASSES', 'all']))


def check_visual(model):
    reference = model.zs_clip_model.visual.state_dict()
    for key, value in model.image_encoder.state_dict().items():
        if not torch.equal(reference[key], value):
            raise RuntimeError('Distinct visual branches: ' + key)


def verify_batch(model, images, logits, scores):
    original = model(images)
    for found, expected in zip(logits, original):
        torch.testing.assert_close(found, expected / 100, atol=1e-6, rtol=1e-5)
    ref = -S_MCM_Score(original[0] / 100, original[1] / 100, 1., 196 / 1000, topk=K)
    np.testing.assert_allclose(scores['repo_S'].cpu().numpy(), ref, atol=2e-9, rtol=1e-6)
    print('Direct model and repository score check passed', flush=True)


@torch.no_grad()
def evaluate(args, score_factory=None):
    trainer = build_trainer(config(args))
    directory = (args.models / f'common_{args.shot}shots' /
                 'numneg300_topk50_lamda5_div0.5' / f'seed{args.seed}_all')
    trainer.load_model(str(directory), epoch=50)
    model = trainer.model.eval()
    check_visual(model)
    banks = text_banks(model)
    rescore = score_factory(trainer, model, args.shot) if score_factory else None
    scale = model.logit_scale.exp()
    permutation = torch.randperm(196, generator=torch.Generator().manual_seed(2026)).cuda()
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    all_scores = {}
    for dataset, size in SIZES.items():
        is_id = dataset == 'imagenet'
        original = trainer.test_loader if is_id else set_ood_loader_ImageNet(args, dataset)
        source = SingleView(original.dataset) if is_id else original.dataset
        if not is_id and getattr(args, 'matched_resize', False):
            source.transform = trainer.test_loader.dataset.transform
        loader = DataLoader(source, batch_size=original.batch_size, shuffle=False,
                            num_workers=8, pin_memory=True)
        if len(loader.dataset) != size:
            raise ValueError(f'Unexpected {dataset} size {len(loader.dataset)}')
        batches = []
        for step, batch in enumerate(loader):
            images = batch[0].cuda()
            if is_id and step == 0:
                reference = trainer.parse_batch_test(next(iter(original)))[0]
                torch.testing.assert_close(images, reference, rtol=0, atol=0)
            global_features, patches = model.zs_clip_model.visual(images.type(model.dtype))
            unit_features = normalize(global_features, dim=-1)
            global_features = scale * unit_features
            patches = scale * normalize(patches, dim=-1)
            global_logits = (global_features @ banks['fixed']) / 100
            local = (patches @ banks['learned']) / 100
            negative = (patches @ banks['negative']) / 100
            controls = {key: (patches @ banks[key]) / 100
                        for key in ('fixed', 'context_only', 'projection_only')}
            scores = score_batch(global_logits, local, negative, controls, permutation)
            if step == 0 and is_id:
                verify_batch(model, images, (global_logits, local, negative), scores)
            if rescore is not None:
                scores = rescore(unit_features, scores)
            batches.append(torch.stack(list(scores.values())).cpu().numpy())
            if step % 50 == 0:
                print(dataset, step, len(loader), round(monotonic() - start, 1), flush=True)
        values = np.concatenate(batches, axis=1)
        if values.shape[1] != size or not np.isfinite(values).all():
            raise ValueError(f'Incomplete or invalid scores on {dataset}')
        all_scores[dataset] = dict(zip(scores, values))
        np.savez(args.output / f'{dataset}.npz', **all_scores[dataset])
        if not is_id:
            write_metrics(args.output, all_scores)
    print('Completed', args.shot, args.seed, round(monotonic() - start, 1), flush=True)


def write_metrics(output, all_scores):
    temporary = output / 'metrics.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['score', 'dataset', 'fpr95', 'auroc', 'aupr_id'])
        for key, positive in all_scores['imagenet'].items():
            rows = []
            for name, scores in all_scores.items():
                if name == 'imagenet':
                    continue
                auc, ap, fpr = get_measures(positive, scores[key])
                rows.append(np.array([fpr, auc, ap]) * 100)
                writer.writerow([key, name, *rows[-1]])
            if len(rows) == len(SIZES) - 1:
                writer.writerow([key, 'Mean', *np.mean(rows, axis=0)])
    temporary.replace(output / 'metrics.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shot', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.root = os.environ['MY_DATA']
    args.batch_size = 100
    args.in_dataset = 'imagenet'
    evaluate(args)
