"""Coordinate selected target experiments, completion checks, and resumption."""

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from utils.storage import report_path
from .context import create_context
from .data import make_loader
from .checkpoints import get_target
from .episodes import prepare_episodes
from .evaluation import evaluate_and_save
from .io import single_writer, save_json, file_sha256, digest_json
from .reports import write_episode_tables
from .training import episode_configs, load_episode_selection, select_episode_config, clear_episode_progress


def experiment_identity(ctx, split_manifest):
    """Fingerprint Python implementations and scientific settings for safe resumption."""
    checkpoint_info = {
        group: dict(path=path.as_posix(), sha256=file_sha256(path), heldout=list(ctx.groups[group]))
        for group, path in ctx.checkpoint_paths.items()
    }
    package = Path(__file__).resolve().parent
    root = package.parent
    # Configuration values are recorded separately; editing output paths cannot alter the code hash.
    implementation = sorted(path for path in package.glob("*.py") if path.name != "config.py")
    implementation += [root / relative for relative in (
        "utils/process.py", "utils/sampler.py", "utils/storage.py",
        "layer/aug_graph.py", "layer/encoder.py",
    )]
    source_hashes = {path.relative_to(root).as_posix(): file_sha256(path) for path in implementation}
    settings = deepcopy(ctx.config)
    settings.pop("paths")
    settings.pop("output")
    settings = json.loads(json.dumps(settings, allow_nan=False))
    return dict(
        protocol="mkmln_python_few_shot_v1", configuration=settings,
        selected_targets=list(ctx.target_groups), train_seeds=list(ctx.train_seeds),
        num_episodes=ctx.num_episodes, k_shot=ctx.k_shot, val_fraction=ctx.val_fraction,
        code_sha256=digest_json(source_hashes),
        shared_adapter_config=dict(init=ctx.config["training"]["init_mode"],
                                   mapping_lr=ctx.config["training"]["mapping_lr"]),
        config_selection="fixed_shared_configuration_best_validation_epoch_per_seed",
        source_checkpoints=checkpoint_info, split_manifest_sha256=digest_json(split_manifest),
    )


def read_completed(folder, identity, labels, part, winner):
    marker = folder / 'metrics.json'
    if winner is None or not marker.is_file():
        return None
    metrics = json.loads(marker.read_text(encoding='utf-8'))
    if any(metrics.get(k) != v for k, v in identity.items()):
        raise ValueError(f'Saved result does not match this seed or episode: {folder}')
    seed_row = next(r for r in winner['seed_results'] if r['train_seed'] == identity['train_seed'])
    if (metrics['init'] != winner['init'] or metrics['mapping_lr'] != winner['mapping_lr']
            or metrics['best_epoch'] != seed_row['best_epoch'] or metrics['val_acc'] != seed_row['val_acc']
            or not np.isclose(metrics['selection_mean_val_acc'], winner['mean_val_acc'], rtol=0, atol=1e-12)):
        raise ValueError(f'Seed result differs from the shared validation selection: {folder}')
    predictions, weights = folder / 'test_predictions.npz', folder / 'best.pth'
    if not predictions.is_file() or not weights.is_file():
        return None
    with np.load(predictions, allow_pickle=False) as data:
        nodes = part['test']
        if not {'node_id', 'y_true', 'y_pred', 'logits', 'features'} <= set(data.files):
            raise ValueError(f'Incomplete prediction archive: {predictions}')
        truth, predicted = data['y_true'], data['y_pred']
        if (not np.array_equal(data['node_id'], nodes) or not np.array_equal(truth, labels[nodes])
                or predicted.shape != truth.shape
                or not np.isclose(metrics['test_acc'], np.mean(predicted == truth))):
            raise ValueError(f'Prediction/partition mismatch: {predictions}')
    return metrics


def run_all_episodes(ctx):
    with single_writer(ctx.output_dir):
        if not ctx.config["output"]["resume"] and ((ctx.output_dir / "experiment.json").exists() or (ctx.output_dir / "targets").exists()):
            raise FileExistsError("Results already exist and resume is disabled; choose a new output directory.")
        labels_by_target = {t: ctx.graphs[t].y.cpu().numpy().reshape(-1) for t in ctx.target_groups}
        partitions, manifest = prepare_episodes(ctx, ctx.output_dir, labels_by_target, file_sha256(ctx.data_path))
        spec = experiment_identity(ctx, manifest)
        run_id = digest_json(spec)
        manifest_file = ctx.output_dir / 'experiment.json'
        if manifest_file.is_file():
            if json.loads(manifest_file.read_text(encoding='utf-8')) != spec:
                raise ValueError(f'Settings, weights, or splits changed; choose a new output directory. Existing manifest: {manifest_file}')
        else:
            save_json(manifest_file, spec)
        n_tasks = len(partitions) * ctx.num_episodes
        total = n_tasks * len(ctx.train_seeds)
        print(f'Validated {n_tasks} episodes. All seeds share node indices in {ctx.output_dir / "splits"}', flush=True)

        records, pending = [], {t: [] for t in ctx.target_groups}
        for target, episodes in partitions.items():
            for episode_id, part in enumerate(episodes):
                folder = ctx.output_dir / 'targets' / target / f'episode_{episode_id:03d}'
                rel = f'{target}/episode_{episode_id:03d}.npz'
                identity = dict(target=target, group=ctx.target_groups[target], episode_id=episode_id,
                                run_id=run_id, indices='splits/' + rel, split_sha256=manifest['files'][rel])
                saved = load_episode_selection(ctx, folder, identity)
                winner = saved['candidates'][saved['winner_index']] if saved is not None else None
                missing = []
                for seed in ctx.train_seeds:
                    restored = read_completed(folder / f'seed_{seed}', dict(**identity, train_seed=seed),
                                              labels_by_target[target], part, winner)
                    if restored is None:
                        missing.append(seed)
                    else:
                        records.append(restored)
                if missing:
                    pending[target].append((part, identity, folder, missing))
                else:
                    clear_episode_progress(ctx, folder, target)
        write_episode_tables(ctx, records, ctx.output_dir, ctx.num_episodes, ctx.bootstrap_seed)
        print(f'Saved {len(records)}/{total} seed results; {total - len(records)} remain.', flush=True)
        for target, jobs in pending.items():
            if not jobs:
                continue
            dataset, samples, backbone, checkpoint, _ = get_target(ctx, target)
            labels = labels_by_target[target]
            for part, identity, folder, missing in jobs:
                folder.mkdir(parents=True, exist_ok=True)
                train, val, test = (part[k] for k in ('train', 'val', 'test'))
                config, by_seed = select_episode_config(ctx, 
                    dataset, backbone, train, [samples[i] for i in val], identity, folder)
                mean_val = float(np.mean([by_seed[seed][0] for seed in ctx.train_seeds]))
                query_samples = [samples[i] for i in test]
                for seed in missing:
                    score, epoch, weights = by_seed[seed]
                    test_loader = make_loader(ctx, query_samples, shuffle=False, seed=ctx.eval_seed)
                    metrics = dict(**identity, train_seed=seed, init=config[0], mapping_lr=config[1],
                                   candidate_count=len(episode_configs(ctx)), selection_mean_val_acc=mean_val,
                                   head_lr=ctx.head_lr, align_coef=ctx.align_coef, dropout=ctx.config["adapter"]["dropout"],
                                   align_knn=ctx.config["adapter"]["align_knn"], align_samples=ctx.config["adapter"]["align_samples"],
                                   route_metric_coef=ctx.config["adapter"]["route_metric_coef"],
                                   route_temperature=ctx.config["adapter"]["route_temperature"],
                                   route_top_k=ctx.config["adapter"]["route_top_k"], n_train=len(train), n_val=len(val), n_test=len(test),
                                   k_shot=ctx.k_shot, best_epoch=epoch, val_acc=score, epochs=ctx.epochs,
                                   check_every=ctx.check_every, eval_seed=ctx.eval_seed,
                                   pretrained_checkpoint=checkpoint.as_posix())
                    completed = evaluate_and_save(ctx, dataset, backbone, config[0], weights, test_loader, test,
                                                  labels, folder / f'seed_{seed}', metrics)
                    records.append(completed)
                    print(f"{len(records)}/{total}  {target}  episode {identity['episode_id']:03d}  "
                          f"seed {seed}  {config[0]}/{config[1]:g}  test={completed['test_acc']:.2%}  "
                          f"Macro-F1={completed['macro_f1']:.2%}  BA={completed['balanced_accuracy']:.2%}",
                          flush=True)
                # All configured seed result directories have been committed.
                clear_episode_progress(ctx, folder, target)
                write_episode_tables(ctx, records, ctx.output_dir, ctx.num_episodes, ctx.bootstrap_seed)
        if len(records) != total:
            raise RuntimeError(f'Expected {total} seed-level results, got {len(records)}.')
    return pd.read_csv(report_path(ctx.output_dir / "target_summary.csv"))


def run_experiment(config=None):
    """Prepare explicit experiment state, then run or resume the configured target tasks.

    Returns the target-summary DataFrame. Importing this module performs no input/output work.
    """
    return run_all_episodes(create_context(config))
