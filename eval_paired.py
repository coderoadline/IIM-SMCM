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


def score_batch(global_logits, local, negative, permutation):
    """Evaluate class alignment and its controls on identical logits."""
    probabilities = global_logits.softmax(-1)
    global_max = probabilities.amax(1)
    pos = local.exp()
    mass = pos.sum(2, keepdim=True)
    forward = pos / (mass + negative.exp().sum(2, keepdim=True))
    backward = spatial(pos)
    evidence = 2 * (forward * backward).sqrt()
    local_top = evidence.flatten(1).topk(K, dim=1)
    classes = local_top.indices % probabilities.shape[1]
    base = global_max + local_top.values.mean(1)
    joint = top_mean(evidence + probabilities.unsqueeze(1))
    fixed = (local_top.values + probabilities.gather(1, classes)).mean(1)
    if (joint > base + 1e-8).any() or (fixed > joint + 1e-8).any():
        raise ValueError('Invalid class alignment penalty')

    # Force a single class for all K patches, or relax the class constraint
    # by using the midpoint of independent and joint evidence.
    class_top = evidence.topk(K, dim=1).values.mean(1)
    coherent = (probabilities + class_top).amax(1)
    shuffled = probabilities[:, permutation].unsqueeze(1)
    return {
        'repo_S': global_max + top_mean(pos / mass) + top_mean(backward),
        'paper_S': global_max + top_mean(forward) + top_mean(backward),
        'pair_only': base,
        'joint': joint,
        'fixed_indices': fixed,
        'shuffled': top_mean(evidence + shuffled),
        'class_independent': global_max + class_top.amax(1),
        'one_class': coherent,
        'soft_joint': (base + joint) / 2,
        'soft_one_class': (base + coherent) / 2,
        'local_only': local_top.values.mean(1),
        'local_joint': top_mean(evidence + 0.5 * probabilities.unsqueeze(1)),
        'global_joint': top_mean(evidence + 2 * probabilities.unsqueeze(1)),
    }


def text_banks(model):
    fixed, learned, negative = model.prompt_learner()
    frozen, trained = model.zs_text_encoder, model.text_encoder
    banks = {
        'fixed': frozen(fixed, model.global_tokenized_prompts),
        'learned': trained(learned, model.local_tokenized_prompts),
        'negative': trained(negative, model.neg_tokenized_prompts),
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
def evaluate(args):
    trainer = build_trainer(config(args))
    directory = (args.models / f'common_{args.shot}shots' /
                 'numneg300_topk50_lamda5_div0.5' / f'seed{args.seed}_all')
    trainer.load_model(str(directory), epoch=50)
    model = trainer.model.eval()
    check_visual(model)
    banks = text_banks(model)
    scale = model.logit_scale.exp()
    permutation = torch.randperm(1000, generator=torch.Generator().manual_seed(2026)).cuda()
    start = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    all_scores = {}
    for dataset, size in SIZES.items():
        is_id = dataset == 'imagenet'
        original = trainer.test_loader if is_id else set_ood_loader_ImageNet(args, dataset)
        source = SingleView(original.dataset) if is_id else original.dataset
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
            global_features = scale * normalize(global_features, dim=-1)
            patches = scale * normalize(patches, dim=-1)
            global_logits = (global_features @ banks['fixed']) / 100
            local = (patches @ banks['learned']) / 100
            negative = (patches @ banks['negative']) / 100
            scores = score_batch(global_logits, local, negative, permutation)
            if step == 0 and is_id:
                verify_batch(model, images, (global_logits, local, negative), scores)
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
