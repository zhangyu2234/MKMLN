"""Draw and validate archived support, validation, and query partitions."""

from math import comb
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from utils.storage import replace_file
from .io import save_json, file_sha256


def draw_episode(ctx, labels, rng):
    support, remaining = [], []
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        support.extend(ids[:ctx.k_shot])
        remaining.extend(ids[ctx.k_shot:])
    remaining = np.asarray(remaining, dtype=np.int64)
    rng.shuffle(remaining)
    n_val = int(len(remaining) * ctx.val_fraction)
    return {'train': np.sort(support), 'val': np.sort(remaining[:n_val]),
            'test': np.sort(remaining[n_val:])}


def validate_episode(ctx, part, labels):
    nodes = np.arange(len(labels))
    if set(part) != {'train', 'val', 'test'} or any(
        a.ndim != 1 or a.dtype.kind not in 'iu' for a in part.values()
    ):
        raise ValueError('Episode must contain three integer node-index arrays.')
    if not np.array_equal(np.sort(np.concatenate(list(part.values()))), nodes):
        raise ValueError('Support, validation and query must form a disjoint partition.')
    classes = np.unique(labels)
    if len(part["val"]) == 0 or len(part["test"]) == 0:
        raise ValueError("Validation and query partitions must be nonempty.")
    if not np.array_equal(np.sort(labels[part['train']]), np.repeat(classes, ctx.k_shot)):
        raise ValueError('Invalid number of supports for a target class.')
    if len(part['val']) != int((len(labels) - len(part['train'])) * ctx.val_fraction):
        raise ValueError('Unexpected number of validation nodes.')
    if not np.array_equal(np.unique(labels[part['test']]), classes):
        raise ValueError('Missing query samples for a target class.')


def prepare_episodes(ctx, output_dir, labels_by_target, graph_digest):
    # Publish all tasks together so that another method can consume the same complete plan.
    for target, labels in labels_by_target.items():
        _, counts = np.unique(labels, return_counts=True)
        if np.any(counts <= ctx.k_shot):
            raise ValueError(f"{target}: each class needs more nodes than k_shot.")
        remaining = len(labels) - len(counts) * ctx.k_shot
        n_val = int(remaining * ctx.val_fraction)
        if n_val < 1 or remaining - n_val < len(counts):
            raise ValueError(f"{target}: insufficient validation/query nodes for this shot count.")
        capacity = 1
        for count in counts:
            capacity *= comb(int(count), ctx.k_shot)
        if capacity < ctx.num_episodes:
            raise ValueError(f"{target}: only {capacity} distinct support sets exist, fewer than {ctx.num_episodes} episodes.")
    folder = output_dir / 'splits' 
    spec = dict(graph_sha256=graph_digest, episodes_per_target=ctx.num_episodes, k_shot=ctx.k_shot,
                val_fraction=ctx.val_fraction, targets=sorted(labels_by_target),
                format='target/episode_NNN.npz', index_keys={'support': 'train', 'validation': 'val', 'query': 'test'})
    if not folder.exists():
        rng = np.random.default_rng(ctx.config["episodes"]["split_seed"])
        with tempfile.TemporaryDirectory(dir=output_dir, prefix='.plan-') as temp:
            staged = Path(temp) / 'splits'
            if ctx.prior_splits is not None:
                shutil.copytree(ctx.prior_splits, staged)
            else:
                checksums = {}
                for target, labels in labels_by_target.items():
                    (staged / target).mkdir(parents=True)
                    seen_supports = set()
                    for episode_id in range(ctx.num_episodes):
                        for attempt in range(ctx.config["episodes"]["max_split_attempts"]):
                            part = draw_episode(ctx, labels, rng)
                            support = tuple(part['train'])
                            if support in seen_supports:
                                continue
                            try:
                                validate_episode(ctx, part, labels)
                            except ValueError:
                                continue
                            break
                        else:
                            raise ValueError(f"Could not draw a distinct valid episode for {target}; reduce count/shot/validation fraction or increase max_split_attempts.")
                        seen_supports.add(support)
                        validate_episode(ctx, part, labels)
                        rel = f'{target}/episode_{episode_id:03d}.npz'
                        np.savez_compressed(staged / rel, **part)
                        checksums[rel] = file_sha256(staged / rel)
                save_json(staged / 'manifest.json', dict(spec=spec, files=checksums))
            parts, manifest = load_episode_plan(ctx, staged, labels_by_target, spec)
            replace_file(staged, folder)
            return parts, manifest
    return load_episode_plan(ctx, folder, labels_by_target, spec)


def load_episode_plan(ctx, folder, labels_by_target, spec):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['spec'] != spec:
        raise ValueError(f'Settings do not match the archived split plan: {folder}')
    all_parts = {}
    expected_paths = set()
    for target, labels in labels_by_target.items():
        episodes, seen_supports = [], set()
        for episode_id in range(ctx.num_episodes):
            rel = f'{target}/episode_{episode_id:03d}.npz'
            expected_paths.add(rel)
            if file_sha256(folder / rel) != manifest['files'][rel]:
                raise ValueError(f'Archived split changed: {rel}')
            with np.load(folder / rel, allow_pickle=False) as f:
                part = {k: f[k] for k in f.files}
            validate_episode(ctx, part, labels)
            support = tuple(sorted(part['train']))
            if support in seen_supports:
                raise ValueError(f'Repeated support set: {rel}')
            seen_supports.add(support)
            episodes.append(part)
        all_parts[target] = episodes
    if set(manifest['files']) != expected_paths:
        raise ValueError('Unexpected files in the episode manifest.')
    return all_parts, manifest
