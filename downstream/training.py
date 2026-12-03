"""Train each seed using one configuration shared by every target domain."""

import json
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from utils.storage import latest_checkpoint, save_rolling, clear_generated_checkpoints
from .data import seed_training, make_loader
from .checkpoints import new_adapter
from .io import save_json


@torch.no_grad()
def predict(ctx, model, batches):
    model.eval()
    labels, preds = [], []
    for batch in batches:
        batch = batch.to(ctx.device)
        logits, _ = model(batch, predict_only=True)
        labels.append(batch.y.cpu())
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(labels).numpy(), torch.cat(preds).numpy()


def episode_rng_state(ctx, train_loader, val_loader):
    # Store NumPy's legacy generator as plain Python values for weights_only=True.
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(ctx.device) if ctx.device.type == 'cuda' else None,
        'train_loader': train_loader.generator.get_state(),
        'val_loader': val_loader.generator.get_state(),
    }


def restore_episode_rng(ctx, state, train_loader, val_loader):
    random.setstate(state['python'])
    algorithm, keys, position, has_gauss, cached_gaussian = state['numpy']
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position,
                         has_gauss, cached_gaussian))
    torch.set_rng_state(state['torch'])
    if (state['cuda'] is None) != (ctx.device.type != 'cuda'):
        raise ValueError('A partially trained episode must resume on the same device type.')
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], ctx.device)
    train_loader.generator.set_state(state['train_loader'])
    val_loader.generator.set_state(state['val_loader'])


def fit_episode(ctx, dataset, backbone, config, train_nodes, val_loader, train_seed,
                progress_path, identity):
    """Resume from the last saved epoch; evaluate the validation winner downstream."""
    init, lr = config
    progress_path = Path(progress_path)
    seed_training(train_seed)
    model = new_adapter(ctx, backbone, dataset, init)
    groups = [{'params': [*model.input_lin.parameters(), model.prompt_z], 'lr': lr},
              {'params': model.head.parameters(), 'lr': ctx.head_lr}]
    optimizer = torch.optim.Adam(groups, weight_decay=ctx.config["training"]["weight_decay"])
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    train_loader = make_loader(ctx, dataset[train_nodes.tolist()], shuffle=True, seed=train_seed)
    best_score, best_epoch, best_weights = -1.0, 0, {}
    first_epoch = 1

    last_checkpoint = latest_checkpoint(progress_path)
    if last_checkpoint.is_file():
        saved = torch.load(last_checkpoint, map_location='cpu', weights_only=True)
        if saved['identity'] != identity:
            raise ValueError(f'Episode checkpoint identity mismatch: {progress_path}')
        completed = saved['epoch']
        if not 1 <= saved['best_epoch'] <= completed <= ctx.epochs:
            raise ValueError(f'Invalid checkpoint epoch: {progress_path}')
        if saved['parameters'].keys() != params.keys() or saved['best_weights'].keys() != params.keys():
            raise ValueError(f'Checkpoint parameter mismatch: {progress_path}')
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(saved['parameters'][name])
        optimizer.load_state_dict(saved['optimizer'])
        best_score, best_epoch, best_weights = saved['best_score'], saved['best_epoch'], saved['best_weights']
        restore_episode_rng(ctx, saved['rng'], train_loader, val_loader)
        first_epoch = completed + 1
        del saved
        print(f'Resumed {progress_path.name}: {completed}/{ctx.epochs} epochs completed.', flush=True)

    for epoch in range(first_epoch, ctx.epochs + 1):
        model.train()
        model.pretrained_model.eval()
        for batch in train_loader:
            batch = batch.to(ctx.device)
            optimizer.zero_grad(set_to_none=True)
            logits, curv, shape = model(batch)
            loss = F.cross_entropy(logits, batch.y) + curv + shape
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss: {config}, train seed {train_seed}, epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), ctx.config["training"]["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
        if epoch == 1 or epoch % ctx.check_every == 0 or epoch == ctx.epochs:
            labels, predictions = predict(ctx, model, val_loader)
            score = float((labels == predictions).mean())
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_weights = {name: p.detach().cpu().clone() for name, p in params.items()}
        if epoch % ctx.config["training"]["save_every"] == 0 or epoch == ctx.epochs:
            # The source backbone is frozen and reloaded from its original checkpoint.
            save_rolling(progress_path, {
                'identity': identity, 'epoch': epoch, 'best_epoch': best_epoch,
                'best_score': best_score, 'best_weights': best_weights,
                'parameters': {name: p.detach().cpu() for name, p in params.items()},
                'optimizer': optimizer.state_dict(),
                'rng': episode_rng_state(ctx, train_loader, val_loader),
            })
    return best_score, best_epoch, best_weights


def episode_configs(ctx):
    # A singleton retains the checkpoint format while enforcing one configuration.
    return ((ctx.config["training"]["init_mode"], ctx.config["training"]["mapping_lr"]),)


def load_episode_selection(ctx, episode_dir, identity):
    path = episode_dir / 'selection.json'
    if not path.is_file():
        return None
    selection = json.loads(path.read_text(encoding='utf-8'))
    candidates = selection['candidates']
    configs = episode_configs(ctx)
    if (any(selection.get(k) != v for k, v in identity.items())
            or selection['train_seeds'] != list(ctx.train_seeds)
            or [(r['init'], r['mapping_lr']) for r in candidates] != list(configs)):
        raise ValueError(f'Episode selection identity or candidate mismatch: {path}')
    for row in candidates:
        scores = row['seed_results']
        if ([s['train_seed'] for s in scores] != list(ctx.train_seeds)
                or any(not 0 <= s['val_acc'] <= 1 or not 1 <= s['best_epoch'] <= ctx.epochs for s in scores)
                or row['mean_val_acc'] != float(np.mean([s['val_acc'] for s in scores]))):
            raise ValueError(f'Invalid per-seed validation results: {path}')
    # The validation set is identical for every seed. Ignore roundoff in a tied mean.
    winner = max(range(len(candidates)), key=lambda i: round(candidates[i]['mean_val_acc'], 14))
    if selection['winner_index'] != winner:
        raise ValueError(f'Incorrect mean-validation winner: {path}')
    return selection


def select_episode_config(ctx, dataset, backbone, train_nodes, val_samples, identity, episode_dir):
    """Return the fixed shared configuration and each seed's best validation weights."""
    configs = episode_configs(ctx)
    cached = load_episode_selection(ctx, episode_dir, identity)
    indices = range(len(configs)) if cached is None else [cached['winner_index']]
    candidates, winner_by_seed = [], {}
    winner_index, best_mean = None, -1.0
    for index in indices:
        init, lr = configs[index]
        per_seed, seed_results = {}, []
        for seed in ctx.train_seeds:
            folder = episode_dir / f'seed_{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            progress = folder / f'candidate_{index}.pth'
            candidate_id = dict(**identity, train_seed=seed, candidate_index=index, init=init, mapping_lr=lr)
            checkpoint = None
            if cached is not None:
                previous = latest_checkpoint(progress)
                if previous.is_file():
                    checkpoint = torch.load(previous, map_location='cpu', weights_only=True)
                    if checkpoint['identity'] != candidate_id:
                        raise ValueError(f'Candidate checkpoint identity mismatch: {previous}')
            if checkpoint is not None and checkpoint['epoch'] == ctx.epochs:
                score, epoch, weights = checkpoint['best_score'], checkpoint['best_epoch'], checkpoint['best_weights']
            else:
                val_loader = make_loader(ctx, val_samples, shuffle=False, seed=ctx.eval_seed)
                score, epoch, weights = fit_episode(ctx, dataset, backbone, (init, lr), train_nodes, val_loader,
                                                    seed, progress, candidate_id)
            per_seed[seed] = (score, epoch, weights)
            seed_results.append(dict(train_seed=seed, val_acc=score, best_epoch=epoch))
        mean_score = float(np.mean([r['val_acc'] for r in seed_results]))
        row = dict(init=init, mapping_lr=lr, mean_val_acc=mean_score, seed_results=seed_results)
        if cached is not None:
            if row != cached['candidates'][index]:
                raise ValueError(f'Restored winner differs from the saved selection: {episode_dir}')
            return configs[index], per_seed
        candidates.append(row)
        if round(mean_score, 14) > round(best_mean, 14):
            best_mean, winner_index, winner_by_seed = mean_score, index, per_seed

    save_json(episode_dir / 'selection.json',
              dict(**identity, train_seeds=list(ctx.train_seeds), candidates=candidates, winner_index=winner_index))
    return configs[winner_index], winner_by_seed


def clear_episode_progress(ctx, episode_dir, target):
    # Call only after all seed-specific query results are committed.
    if ctx.config["output"]["keep_training_checkpoints"]:
        return
    for seed in ctx.train_seeds:
        for index in range(len(episode_configs(ctx))):
            clear_generated_checkpoints(episode_dir / f'seed_{seed}' / f'candidate_{index}.pth')
