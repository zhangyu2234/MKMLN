"""MKMLN backbone, central-difference perturbation, and geometric losses."""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data

from layer.aug_graph import knn_graphs
from layer.encoder import PooLedSubgraphGNN
from .geometry import (
    RiemannianPrototypeManager,
    diagonal_metric,
    matrix_log_diag,
)

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature, EPS=1e-6):
        super(ContrastiveLoss, self).__init__()

        self.temperature = temperature
        self.EPS = EPS

    def forward(self, z, z_aug):
        # z -> B, d
        # z_aug -> B, M, d

        z = F.normalize(z, dim=-1)
        z_aug = F.normalize(z_aug, dim=-1)

        pos_sim = torch.exp(-torch.sum((z_aug - z.unsqueeze(1))**2, dim=-1) / self.temperature) # B, M
        neg_sim = torch.exp(-torch.sum((z.unsqueeze(0) - z.unsqueeze(1))**2, dim=-1) / self.temperature) # B, B

        div = (neg_sim.sum(1) - neg_sim.diag()).unsqueeze(-1) + pos_sim

        loss = -torch.log(pos_sim / (div + self.EPS))
        return loss.mean()


class CentralDifferenceSparsePerturbation(nn.Module):
    def __init__(self, num_generators, hid_dim, att_dim, epsilon=0.1):
        super(CentralDifferenceSparsePerturbation, self).__init__()
        self.num_generators = num_generators
        self.epsilon = float(epsilon)
        self.centers = nn.Parameter(torch.empty(num_generators, hid_dim))
        self.directions = nn.Parameter(torch.empty(num_generators, hid_dim))
        nn.init.orthogonal_(self.centers.data)
        nn.init.orthogonal_(self.directions.data)
        self.att_proj = nn.Linear(hid_dim, att_dim)

    def _fixed_neighbors(self, x, batch, batch_size, knn):
        center_query = self.att_proj(self.centers)
        node_key = self.att_proj(x)
        center_score = torch.sigmoid(center_query @ node_key.t())
        B, N = batch_size, x.shape[0]
        graph_mask = (
            batch.view(1, 1, N)
            == torch.arange(B, device=x.device).view(B, 1, 1)
        )
        scores = center_score.unsqueeze(0).expand(B, -1, -1)
        scores = scores.masked_fill(~graph_mask, float('-inf'))
        nodes_per_graph = torch.bincount(batch, minlength=B)
        k_eff = min(int(knn), int(nodes_per_graph.min().item()))
        if k_eff <= 0:
            raise ValueError('Every graph must contain at least one node.')
        neighbor_weight, neighbor_index = torch.topk(
            scores, k=k_eff, dim=-1, largest=True
        )
        return neighbor_index, neighbor_weight

    def _build_graph(self, x, edge_index, edge_weight, batch, batch_size,
                     perturb_nodes, neighbor_index, neighbor_weight):
        B, M, N = batch_size, self.num_generators, x.shape[0]
        BM, K = B * M, neighbor_index.shape[-1]
        perturb_index = torch.arange(BM, device=x.device) + N
        src = neighbor_index.reshape(BM, K).reshape(-1)
        dst = perturb_index.unsqueeze(1).expand(BM, K).reshape(-1)
        add_edge_index = torch.stack([src, dst], dim=0)
        new_edge_index = torch.cat([edge_index, add_edge_index], dim=-1)
        if edge_weight is None:
            edge_weight = torch.ones(
                edge_index.shape[1], device=x.device, dtype=x.dtype
            )
        add_edge_weight = neighbor_weight.reshape(-1).to(edge_weight.dtype)
        new_edge_weight = torch.cat([edge_weight, add_edge_weight], dim=0)
        new_x = torch.cat([x, perturb_nodes], dim=0)
        perturb_batch = torch.arange(B, B + BM, device=x.device)
        new_batch = torch.cat([batch, perturb_batch], dim=0)
        return Data(
            x=new_x, edge_index=new_edge_index,
            edge_weight=new_edge_weight, batch=new_batch, batch_size=B
        )

    def forward(self, x, edge_index, edge_weight, batch, batch_size, knn):
        B, M = batch_size, self.num_generators
        direction = F.normalize(self.directions, p=2, dim=-1, eps=1e-6)
        p_plus = self.centers + self.epsilon * direction
        p_minus = self.centers - self.epsilon * direction
        p_plus = p_plus.unsqueeze(0).expand(B, -1, -1).reshape(B * M, -1)
        p_minus = p_minus.unsqueeze(0).expand(B, -1, -1).reshape(B * M, -1)
        neighbor_index, neighbor_weight = self._fixed_neighbors(
            x, batch, B, knn
        )
        graph_plus = self._build_graph(
            x, edge_index, edge_weight, batch, B, p_plus,
            neighbor_index, neighbor_weight
        )
        graph_minus = self._build_graph(
            x, edge_index, edge_weight, batch, B, p_minus,
            neighbor_index, neighbor_weight
        )
        return graph_plus, graph_minus


class ManifoldGlueLoss(nn.Module):
    def __init__(self, geo_regular_coef: float, shape_regular_coef: float = 0.01):
        super(ManifoldGlueLoss, self).__init__()

        self.geo_regular_coef = geo_regular_coef
        self.shape_regular_coef = shape_regular_coef

    def forward(self, log_r_matrix):
        # Split the diagonal log-metric into normalized log-volume and
        # determinant-one shape components.
        log_r_volume = log_r_matrix.mean(dim=-1, keepdim=True)
        log_r_shape = log_r_matrix - log_r_volume

        curv_loss = torch.mean((log_r_volume[0] - log_r_volume[1])**2)
        shape_loss = torch.mean((log_r_shape[0] - log_r_shape[1])**2)

        return (self.geo_regular_coef * curv_loss,
                self.geo_regular_coef * self.shape_regular_coef * shape_loss)


class MKMLN(nn.Module):
    def __init__(self, num_generators, in_dim, hid_dim, att_dim, conv_name, n_layers, normalize=True, bias=True, 
                 norm_str='layer_norm', act_str='relu', drop=0.0, knn=5, temperature=1.0, geo_regular_coef=0.1,
                 shape_regular_coef=0.01, perturb_epsilon=0.1, dataset_names=None,
                 prototype_ema=0.99, prototype_temperature=1.0):
        super(MKMLN, self).__init__()

        self.knn = knn
        self.num_generators = num_generators
        self.input_lin = nn.Linear(in_dim, hid_dim)
        self.graph_perturb = CentralDifferenceSparsePerturbation(
            num_generators, hid_dim, att_dim, epsilon=perturb_epsilon
        )
        self.encoder = PooLedSubgraphGNN(conv_name, n_layers, hid_dim, hid_dim, normalize, bias, norm_str, act_str, drop)
        self.contra_loss = ContrastiveLoss(temperature)

        if dataset_names is None or not dataset_names:
            raise ValueError("dataset_names must explicitly list the source domains.")
        self.prototype_manager = RiemannianPrototypeManager(
            dataset_names, hid_dim, num_generators, ema_alpha=prototype_ema,
            temperature=prototype_temperature,
        )
        self.geo_loss = ManifoldGlueLoss(geo_regular_coef, shape_regular_coef)


    def forward(self, graph: Data):
        x = graph.x.clone() # total sampled nodes, input dimension
        B = graph.batch_size # Number of sampled subgraphs.

        x = self.input_lin(x) # batch, hid
        graph_plus, graph_minus = self.graph_perturb(
            x, graph.edge_index, getattr(graph, 'edge_weight', None),
            graph.batch, B, self.knn
        )

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
        z_plus_all = self.encoder(graph_plus)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, x.device)
        z_minus_all = self.encoder(graph_minus)

        z_center = 0.5 * (z_plus_all[:B] + z_minus_all[:B])
        z_plus = z_plus_all[B:].reshape(B, self.num_generators, -1)
        z_minus = z_minus_all[B:].reshape(B, self.num_generators, -1)
        z_tan_raw = (z_plus - z_minus) / (2.0 * self.graph_perturb.epsilon)
        tan_norm = torch.sqrt(
            torch.sum(z_tan_raw ** 2, dim=-1, keepdim=True) + 1e-8
        )
        frame = torch.linalg.qr(z_tan_raw.transpose(-1, -2))[0]
        frame = frame.transpose(-1, -2).detach()
        z_tan = frame * tan_norm

        return z_center, z_tan

    def local_struct_loss(self, z, z_tan):
        c1_loss = self.contra_loss(z, z.unsqueeze(1)+z_tan)
        return c1_loss

    def update_prototype(self, z, z_tan, data_name_map):
        z = z.detach()
        z_tan = z_tan.detach()

        self.prototype_manager.update_prototype(z, z_tan, data_name_map)

    def prototype_loss(self, z, data_name_map):
        return self.prototype_manager.loss(z, data_name_map)

    def get_all_prototypes(self):
        return self.prototype_manager.get_all_prototypes()



    ## Stage 2
    @staticmethod
    def knn_graph(h, top_k, is_cross=False, data_name_map=None, return_weight=False, is_to_undirected=False):

        # h -> B, d
        N = h.shape[0]
        if top_k >= N:
            top_k = N - 1

        similarity = h @ h.t() # B, B

        if is_cross:
            assert data_name_map is not None
            group_i = data_name_map.unsqueeze(1) # B, 1
            group_j = data_name_map.unsqueeze(0) # 1, B
            mask = group_i != group_j

            sim_masked = similarity.clone()
            sim_masked[~mask] = float('-inf')

            return knn_graphs(sim_masked, top_k, return_weights=return_weight, is_to_undirected=is_to_undirected)

        else:
            return knn_graphs(similarity, top_k, return_weights=return_weight, is_to_undirected=is_to_undirected)



    # Stages 2 and 3
    def manifold_gluing_loss(self, z_tan, triple_paths):
        # triple_paths -> path_sample_times, 3, num_patch_samples -> 3, num_patch_samples
        # z_tan -> batch_size(B), num_generators(M), hid_dim

        if triple_paths.numel() > 0:
            metric = diagonal_metric(z_tan) # B, M
            curv_loss, shape_loss = self.gluing_loss_from_metric(metric, triple_paths)

            geo_loss = curv_loss + shape_loss

        else:
            geo_loss = torch.zeros(1, device=z_tan.device, dtype=z_tan.dtype, requires_grad=True).squeeze()

        return geo_loss


    # Stages 2 and 3
    def gluing_loss_from_metric(self, metric, triple_paths):
        vi, vj, vk = triple_paths[0], triple_paths[1], triple_paths[2]
        metric_i, metric_j, metric_k = metric[vi], metric[vj], metric[vk]

        log_r_matrix_ij = matrix_log_diag(metric_i) - matrix_log_diag(metric_j) # 3, T, M
        log_r_matrix_jk = matrix_log_diag(metric_j) - matrix_log_diag(metric_k) # 3, T, M

        log_r_matrix = torch.stack((log_r_matrix_ij, log_r_matrix_jk), dim=0) # 2, 3, T, M

        curv_loss, shape_loss = self.geo_loss(log_r_matrix)
        return curv_loss, shape_loss

     # downstream

    def frozen(self):
        for param in self.parameters():
            param.requires_grad_(False)

    def unfrozen(self):
        for param in self.parameters():
            param.requires_grad_(True)


    def load_state_dict(self, state_dict, strict=True, assign=False):
        proto_z_pattern = re.compile(r'^prototype_manager\.proto_z_(?!tan_)([a-zA-Z0-9_]+)$')
        proto_metric_pattern = re.compile(r'^prototype_manager\.proto_metric_([a-zA-Z0-9_]+)$')
        datasets_to_register = set()

        for key in state_dict.keys():
            match_z = proto_z_pattern.match(key)
            match_metric = proto_metric_pattern.match(key)

            if match_z:
                datasets_to_register.add(match_z.group(1)) # Sanitized domain name.

            elif match_metric:
                datasets_to_register.add(match_metric.group(1)) # Sanitized domain name.

        for safe_name in datasets_to_register:
            z_key = f'prototype_manager.proto_z_{safe_name}'
            tan_key = f'prototype_manager.proto_metric_{safe_name}'


            # Register dynamic prototype buffers before loading a checkpoint.
            if not hasattr(self.prototype_manager, f'proto_z_{safe_name}'):
                z_tensor = state_dict[z_key].to(self.input_lin.weight.device).clone()
                self.prototype_manager.register_buffer(f'proto_z_{safe_name}', z_tensor)

            if not hasattr(self.prototype_manager, f'proto_metric_{safe_name}'):
                tan_tensor = state_dict[tan_key].to(self.input_lin.weight.device).clone()
                self.prototype_manager.register_buffer(f'proto_metric_{safe_name}', tan_tensor)

        result = super().load_state_dict(state_dict, strict=strict, assign=assign)

        self.prototype_manager.rebuild_cache_from_buffers()
        return result
