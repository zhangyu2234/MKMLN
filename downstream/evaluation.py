"""Evaluate validation-selected weights and publish per-node query predictions."""

from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score, balanced_accuracy_score
from utils.storage import atomic_output
from .checkpoints import new_adapter
from .io import atomic_torch_save, save_json


@torch.no_grad()
def evaluate_and_save(ctx, dataset, backbone, init, best_weights, test_loader, test_nodes,
                      labels, seed_dir, metrics):
    """Restore the validation winner and save a single ordered pass over its test nodes."""
    model = new_adapter(ctx, backbone, dataset, init)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != best_weights.keys():
        raise ValueError('The saved parameters do not match the downstream adapter.')
    for name, param in trainable.items():
        param.copy_(best_weights[name])
    model.eval()

    labels_seen, logits_seen, features_seen = [], [], []
    for batch in test_loader:
        batch = batch.to(ctx.device)
        logits, features = model(batch, predict_only=True)
        labels_seen.append(batch.y.reshape(-1).cpu())
        logits_seen.append(logits.cpu())
        features_seen.append(features.cpu())
    node_id = np.asarray(test_nodes, dtype=np.int64)
    y_true = torch.cat(labels_seen).numpy()
    logits = torch.cat(logits_seen).numpy()
    features = torch.cat(features_seen).numpy()
    expected = np.asarray(labels).reshape(-1)[node_id]
    if not np.array_equal(y_true, expected) or len(node_id) != metrics['n_test']:
        raise ValueError('The test loader and saved test-node indices do not agree.')
    if logits.shape != (len(node_id), dataset.num_classes) or features.shape[0] != len(node_id):
        raise ValueError('Unexpected test logit or feature dimensions.')
    if not (np.isfinite(logits).all() and np.isfinite(features).all()):
        raise FloatingPointError('Encountered non-finite test logits or features.')
    y_pred = logits.argmax(axis=1)
    class_ids = np.unique(labels)
    if not np.array_equal(np.unique(y_true), class_ids):
        raise ValueError('The query set must represent all target classes.')
    completed = {
        **metrics, 'test_acc': float(np.mean(y_true == y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=class_ids, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
    }
    seed_dir = Path(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)
    with atomic_output(seed_dir / 'test_predictions.npz') as handle:
        np.savez_compressed(handle, node_id=node_id, y_true=y_true, y_pred=y_pred,
                            logits=logits, features=features)
    state = {name: value.cpu() for name, value in model.state_dict().items()}
    atomic_torch_save({**completed, 'model_state_dict': state}, seed_dir / 'best.pth')
    save_json(seed_dir / 'metrics.json', completed)
    return completed
