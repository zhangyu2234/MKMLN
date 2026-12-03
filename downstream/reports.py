"""Aggregate seed results and compute episode-level bootstrap intervals."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from utils.storage import write_report_csv


@lru_cache(maxsize=32)
def _episode_ci95(scores, bootstrap_seed, resamples, batch_size, confidence):
    # Resample whole episodes; use the same sampled indices for all three metrics.
    values = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(bootstrap_seed)
    sampled_means = np.empty((resamples, values.shape[1]), dtype=np.float64)
    for start in range(0, resamples, batch_size):
        count = min(batch_size, resamples - start)
        indices = rng.integers(len(values), size=(count, len(values)))
        sampled_means[start:start + count] = values[indices].mean(axis=1)
    tail = (1.0 - confidence) * 50.0
    return np.percentile(sampled_means, (tail, 100.0 - tail), axis=0)


def write_episode_tables(ctx, records, output_dir, expected_episodes, bootstrap_seed):
    """Write seed-level tests, complete multi-seed episode means, and across-episode intervals."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = ['test_acc', 'macro_f1', 'balanced_accuracy']
    mean_columns = [f'{m}_mean' for m in metrics]
    episode_keys = ['target', 'episode_id']
    run_keys = episode_keys + ['train_seed']
    n_seeds = len(ctx.train_seeds)
    if not n_seeds or n_seeds != len(set(ctx.train_seeds)) or expected_episodes < 1:
        raise ValueError('Expected a positive number of episodes and distinct training seeds.')

    runs = pd.DataFrame.from_records(records)
    if runs.empty:
        runs = pd.DataFrame(columns=run_keys + metrics)
        episodes = pd.DataFrame(columns=episode_keys + ['seeds_completed'] + mean_columns)
    else:
        if runs[run_keys].isna().any().any() or runs.duplicated(run_keys).any():
            raise ValueError('Missing or duplicate target, episode_id, train_seed combination.')
        if (not runs['episode_id'].isin(range(expected_episodes)).all()
                or not runs['train_seed'].isin(ctx.train_seeds).all()):
            raise ValueError('Episode ID or training seed outside the experiment configuration.')
        values = runs[metrics].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError('Test metrics must be finite values on the 0-1 scale.')
        runs = runs.sort_values(run_keys)
        grouped = runs.groupby(episode_keys, sort=True)
        episodes = grouped[metrics].mean().set_axis(mean_columns, axis='columns')
        episodes.insert(0, 'seeds_completed', grouped.size())
        # Unique, in-range seeds were validated above; n_seeds entries cover every configured seed.
        episodes = episodes.loc[episodes['seeds_completed'] == n_seeds].reset_index()

    summary_columns = ['target', 'runs_completed', 'runs_expected', 'episodes_completed',
                       'episodes_expected', 'status']
    for metric in metrics:
        summary_columns.extend([f'{metric}_mean', f'{metric}_{ctx.ci_label}_low', f'{metric}_{ctx.ci_label}_high'])
    summary_rows = []
    for target, run_count in runs.groupby('target', sort=True).size().items():
        scores = episodes.loc[episodes['target'] == target, mean_columns]
        complete = len(scores) == expected_episodes
        row = dict(target=target, runs_completed=int(run_count), runs_expected=expected_episodes * n_seeds,
                   episodes_completed=len(scores), episodes_expected=expected_episodes,
                   status='complete' if complete else 'partial')
        if not scores.empty:
            row.update(scores.mean().to_dict())
        if complete:
            ordered_scores = tuple(scores.itertuples(index=False, name=None))
            lower, upper = _episode_ci95(ordered_scores, int(bootstrap_seed), ctx.config["bootstrap"]["resamples"],
                                             ctx.config["bootstrap"]["batch_size"], ctx.config["bootstrap"]["confidence"])
            for j, metric in enumerate(metrics):
                row[f'{metric}_{ctx.ci_label}_low'] = float(lower[j])
                row[f'{metric}_{ctx.ci_label}_high'] = float(upper[j])
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows, columns=summary_columns)

    write_report_csv(output_dir / 'all_episodes.csv', runs)
    write_report_csv(output_dir / 'episode_means.csv', episodes)
    write_report_csv(output_dir / 'target_summary.csv', summary)
