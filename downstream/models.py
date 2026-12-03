"""Frozen MKMLN backbone and target adapter, preserving notebook parameter names."""

import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from torch_scatter import scatter_mean
from layer.aug_graph import knn_graphs
from layer.encoder import PooLedSubgraphGNN
from utils.sampler import search_triangels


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

        # Sanitize domain names for prototype buffer registration.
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
        # all_proto_z -> source domains, hidden dimension
        # z -> batch size, hidden dimension
        names, all_proto_z, _ = self.get_all_prototypes()
        all_proto_z = all_proto_z.to(z.device)

        sim = torch.mm(z, all_proto_z.t()) / self.tempreature # B, 2
        loss = F.cross_entropy(sim, data_name_map)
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
        # log_r_matrix -> 2, 3, T, M
        # Split the diagonal log-metric into normalized log-volume and
        # determinant-one shape components.
        log_r_volume = log_r_matrix.mean(dim=-1, keepdim=True)
        log_r_shape = log_r_matrix - log_r_volume

        curv_loss = torch.mean((log_r_volume[0] - log_r_volume[1])**2)
        shape_loss = torch.mean((log_r_shape[0] - log_r_shape[1])**2)

        return (self.geo_regular_coef * curv_loss,
                self.geo_regular_coef * self.shape_regular_coef * shape_loss)


class MKMLN(nn.Module):
    def __init__(self, source_names, num_generators, in_dim, hid_dim, att_dim, conv_name, n_layers, normalize=True, bias=True, 
                 norm_str='layer_norm', act_str='relu', drop=0.0, knn=5, temperature=1.0, geo_regular_coef=0.1,
                 shape_regular_coef=0.01, perturb_epsilon=0.1):
        super(MKMLN, self).__init__()

        self.knn = knn
        self.num_generators = num_generators
        self.input_lin = nn.Linear(in_dim, hid_dim)
        self.graph_perturb = CentralDifferenceSparsePerturbation(
            num_generators, hid_dim, att_dim, epsilon=perturb_epsilon
        )
        self.encoder = PooLedSubgraphGNN(conv_name, n_layers, hid_dim, hid_dim, normalize, bias, norm_str, act_str, drop)
        self.contra_loss = ContrastiveLoss(temperature)

        self.prototype_manager = RiemannianPrototypeManager(source_names, hid_dim, num_generators)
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


            # Register dynamic prototype buffers before loading saved weights.
            if not hasattr(self.prototype_manager, f'proto_z_{safe_name}'):
                z_tensor = state_dict[z_key].to(self.input_lin.weight.device).clone()
                self.prototype_manager.register_buffer(f'proto_z_{safe_name}', z_tensor)

            if not hasattr(self.prototype_manager, f'proto_metric_{safe_name}'):
                tan_tensor = state_dict[tan_key].to(self.input_lin.weight.device).clone()
                self.prototype_manager.register_buffer(f'proto_metric_{safe_name}', tan_tensor)

        result = super().load_state_dict(state_dict, strict=strict, assign=assign)

        self.prototype_manager.rebuild_cache_from_buffers()
        return result


class GraphClassificationHead(nn.Module):
    def __init__(self, hid_dim: int, num_classes: int, drop: float = 0.2):
        super(GraphClassificationHead, self).__init__()
        self.head = nn.Linear(hid_dim, num_classes)
        self.drop = nn.Dropout(drop)

    def forward(self, z: torch.Tensor):
        z = self.drop(z)
        return self.head(z)


class MKMLNAdapter(nn.Module):
    def __init__(self, feature_dim, pretrained_model, in_dim, hid_dim, drop, 
                 align_coef, align_knn, align_samples, num_generators, num_cls,
                 route_metric_coef=1.0, route_temperature=1.0, route_top_k=None, path_sampling="weighted"):
        super(MKMLNAdapter, self).__init__()

        self.input_lin = nn.Linear(feature_dim, in_dim)
        self.pretrained_model = pretrained_model
        self.pretrained_model.frozen()

        self.prompt_z = nn.Parameter(torch.empty(hid_dim, hid_dim)) # Learnable prompt matrix.
        nn.init.orthogonal_(self.prompt_z)

        self.align_coef = align_coef
        self.align_knn = align_knn
        self.align_sample = align_samples
        self.route_metric_coef = route_metric_coef
        self.route_temperature = route_temperature
        self.route_top_k = align_knn if route_top_k is None else route_top_k
        self.path_sampling = path_sampling

        self.head = GraphClassificationHead(hid_dim+2*num_generators, num_cls, drop)

    def forward(self, graph: Data, predict_only=False):
        graph.x = self.input_lin(graph.x) # N, in_dim
        z, z_tan = self.pretrained_model(graph)

        z_adapt = z @ self.prompt_z # B, hid
        z_tan_adapt = z_tan @ self.prompt_z # B, M, hid

        metric_adapt = diagonal_metric(z_tan_adapt) # B, M
        log_metric_adapt = matrix_log_diag(metric_adapt) # B, M

        # proto_z -> k, hid
        # proto_metric -> k, M
        _, proto_z, proto_metric = self.pretrained_model.get_all_prototypes()

        # proto_z -> k, hid
        # proto_metric -> k, M
        weights, log_proto_metric = self.sparse_geometric_routing(
            z_adapt, log_metric_adapt, proto_z, proto_metric
        )
        self.last_routing_weights = weights.detach()

        # Route and aggregate source metrics in the Log-Euclidean space.
        log_metric_align = weights @ log_proto_metric # B, K @ K, M -> B, M
        z_log_metric_adapt = torch.concat([z_adapt, log_metric_adapt, log_metric_align], dim=-1) # B, hid+2M

        if predict_only:
            return self.head(z_log_metric_adapt), z_log_metric_adapt

        curv_loss, shape_loss = self.geometric_transfer_metric(metric_adapt, proto_metric, weights)

        pred = self.head(z_log_metric_adapt)
        return (pred, self.align_coef*curv_loss,
                self.align_coef*shape_loss)


    def sparse_geometric_routing(self, z_adapt, log_metric_adapt, proto_z, proto_metric):
        log_proto_metric = matrix_log_diag(proto_metric) # K, M

        z_adapt_norm = F.normalize(z_adapt, p=2, dim=-1)
        proto_z_norm = F.normalize(proto_z, p=2, dim=-1)
        position_distance = 1.0 - z_adapt_norm @ proto_z_norm.t() # B, K

        metric_difference = log_metric_adapt.unsqueeze(1) - log_proto_metric.unsqueeze(0) # B, 1, M - 1, K, M
        metric_distance = torch.mean(metric_difference ** 2, dim=-1) # B, K

        # Preserve metric-distance ranking but normalize its per-sample scale.
        metric_scale = metric_distance.detach().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        metric_distance = metric_distance / metric_scale
        route_distance = position_distance + self.route_metric_coef * metric_distance # B, K

        num_prototypes = route_distance.shape[1]
        top_k = min(max(1, int(self.route_top_k)), num_prototypes)
        top_distance, top_index = torch.topk(route_distance, k=top_k, dim=-1, largest=False)
        top_weight = torch.softmax(-top_distance / max(self.route_temperature, 1e-6), dim=-1)

        weights = torch.zeros_like(route_distance)
        weights.scatter_(1, top_index, top_weight)
        return weights, log_proto_metric


    def geometric_transfer_metric(self, metric_adapt, proto_metric, routing_weights):
        N = metric_adapt.shape[0] # B
        K = proto_metric.shape[0] # K

        # Use the same sparse source-domain selection in the transfer graph.
        src, dst = torch.nonzero(routing_weights > 0, as_tuple=True)
        cross_edge_index = torch.stack([src, dst + N], dim=0)
        cross_edge_index = to_undirected(cross_edge_index, num_nodes=N+K)

        proto_idx = torch.arange(K, device=metric_adapt.device) + N
        proto_src = proto_idx.unsqueeze(1).expand(-1, K).reshape(-1)
        proto_dst = proto_idx.unsqueeze(0).expand(K, -1).reshape(-1)

        mask = proto_src != proto_dst
        proto_edge_index = torch.stack([proto_src[mask], proto_dst[mask]], dim=0)

        edge_index = torch.concat([cross_edge_index, proto_edge_index], dim=-1)
        # Sample on CPU so weighted multinomial works in deterministic mode.
        paths = search_triangels(edge_index.cpu(), num_patch_samples=self.align_sample,
                                 patch_sample_times=1, sampling_strategy=self.path_sampling).to(edge_index.device)
        if paths.numel() == 0:
            zero = metric_adapt.sum() * 0.0
            return zero, zero

        curv_loss, shape_loss = self.pretrained_model.gluing_loss_from_metric(
            torch.concat([metric_adapt, proto_metric], dim=0), paths[0]
        )
        return curv_loss, shape_loss
