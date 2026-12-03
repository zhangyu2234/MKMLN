"""Diagonal metrics and source-domain prototype tracking."""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean

def diagonal_metric(basis: torch.Tensor) -> torch.Tensor:
    return torch.sum(basis * basis, dim=-1) # B, M


def matrix_log_diag(diag_G: torch.Tensor) -> torch.Tensor:
    EPS=1e-6
    return torch.log(diag_G.clamp(min=EPS))


def matrix_exp_diag(diag_G: torch.Tensor) -> torch.Tensor:
    return torch.exp(diag_G.clamp(max=50))


class RiemannianPrototypeManager(nn.Module):
    def __init__(self, data_list, 
                 hid_dim, num_generators, 
                 ema_alpha=0.99, temperature=1.0):
        super(RiemannianPrototypeManager, self).__init__()

        # Sanitize domain names for registered prototype buffers.
        self.datasets_list = [re.sub(r'[^a-zA-Z0-9_]', '_', name) for name in data_list]
        self.hid_dim = hid_dim

        self.num_generators = num_generators
        self.ema_alpha = ema_alpha
        self.tempreature = temperature

        self._proto_z_dict = {}
        self._proto_metric_dict = {}

        self.prototype_keys = []
        self._sanitized_to_original = {}


    @torch.no_grad()
    def update_prototype(self, z, z_tan, data_name_map):
        # data_name_map -> B -> [0, 1, ....]
        # z -> B, d
        # z_tan -> B, M, d

        dataset_idx = torch.unique(data_name_map).cpu().numpy() # 2
        metric = diagonal_metric(z_tan) # B, M

        log_metric = matrix_log_diag(metric) # B, M
        z_mean = scatter_mean(z, data_name_map, dim=0) # 2, d
        log_metric_mean = scatter_mean(log_metric, data_name_map, dim=0) # 2, M

        for idx in dataset_idx.tolist():
            dataset_name = self.datasets_list[idx]
            if dataset_name not in self._proto_z_dict:
                self._register_new_prototype(dataset_name, z_mean[idx], log_metric_mean[idx])

            else:
                alpha = self.ema_alpha
                proto_z = self._proto_z_dict[dataset_name]
                proto_metric = self._proto_metric_dict[dataset_name]

                log_new_metric = alpha * matrix_log_diag(proto_metric) + (1 - alpha) * log_metric_mean[idx]
                proto_z.copy_(alpha * proto_z + (1 - alpha) * z_mean[idx])
                proto_metric.copy_(matrix_exp_diag(log_new_metric))




    def _register_new_prototype(self, dataset_name, z_mean, log_metric_mean):
        safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', dataset_name)

        p_z = z_mean.detach().clone() # d
        p_metric = matrix_exp_diag(log_metric_mean.detach().clone()) # M

        self.register_buffer(f'proto_z_{safe_name}', p_z)
        self.register_buffer(f'proto_metric_{safe_name}', p_metric)

        self._proto_z_dict[dataset_name] = getattr(self, f'proto_z_{safe_name}')
        self._proto_metric_dict[dataset_name] = getattr(self, f'proto_metric_{safe_name}')

        if dataset_name not in self.prototype_keys:
            self.prototype_keys.append(dataset_name)
            self._sanitized_to_original[safe_name] = dataset_name


    def get_all_prototypes(self):
        names = [name for name in self.datasets_list if name in self.prototype_keys]

        all_z = torch.stack([self._proto_z_dict[name] for name in names], dim=0)
        all_metric = torch.stack([self._proto_metric_dict[name] for name in names], dim=0)

        return names, all_z, all_metric


    def loss(self, z, data_name_map):
        # all_proto_z -> number of observed domains, hidden dimension
        # z -> batch size, hidden dimension
        if not self.prototype_keys:
            return z.sum() * 0.0
        names, all_proto_z, _ = self.get_all_prototypes()
        all_proto_z = all_proto_z.to(z.device)

        sim = torch.mm(z, all_proto_z.t()) / self.tempreature # B, 2
        # Small runs may not yet have observed every domain. Remap available prototypes.
        label_map = torch.full((len(self.datasets_list),), -1, device=z.device, dtype=torch.long)
        for column, name in enumerate(names):
            label_map[self.datasets_list.index(name)] = column
        targets = label_map[data_name_map]
        available = targets >= 0
        if not available.any():
            return z.sum() * 0.0
        loss = F.cross_entropy(sim[available], targets[available])
        return loss

    @torch.no_grad()
    def rebuild_cache_from_buffers(self):
        self._proto_z_dict.clear()
        self._proto_metric_dict.clear()
        self.prototype_keys.clear()
        self._sanitized_to_original.clear()

        prefix = 'proto_z_'
        tan_prefix = 'proto_metric_'

        for name, buffer in self.named_buffers():
            if name.startswith(prefix) and not name.startswith(tan_prefix):
                safe_name = name[len(prefix):] # Sanitized domain name.

                try:
                    origin_name = self._sanitized_to_original.get(safe_name, safe_name)
                except:
                    origin_name = safe_name

                z_buf = getattr(self, name)
                tan_name = f'{tan_prefix}{safe_name}'

                if hasattr(self, tan_name):
                    z_tan_buf = getattr(self, tan_name)

                else:
                    raise ValueError

                self._proto_z_dict[origin_name] = z_buf
                self._proto_metric_dict[origin_name] = z_tan_buf

                if origin_name not in self.prototype_keys:
                    self.prototype_keys.append(origin_name)
                    self._sanitized_to_original[safe_name] = origin_name
