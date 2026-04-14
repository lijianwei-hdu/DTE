from model.basic import EGNN
from model.gcl2 import SEGNO_GCL
from model.layer_no import TimeConv, get_timestep_embedding, TimeConv_x
import torch.nn as nn
import torch

from models.mlp import MultiLayerPerceptron
from models.mlp2 import MultiLayerPerceptron2


class EGNO(EGNN):
    def __init__(self, n_layers, in_node_nf, in_edge_nf, hidden_nf, activation=nn.SiLU(), device='cpu', with_v=False,
                 flat=False, norm=False, use_time_conv=True, num_modes=2, num_timesteps=1, time_emb_dim=32):
        self.time_emb_dim = time_emb_dim
        in_node_nf = in_node_nf + self.time_emb_dim

        super(EGNO, self).__init__(n_layers, in_node_nf, in_edge_nf, hidden_nf, activation, device, with_v, flat, norm)
        self.use_time_conv = use_time_conv
        self.num_timesteps = num_timesteps
        self.device = device
        self.hidden_nf = hidden_nf

        if use_time_conv:
            self.time_conv_modules = nn.ModuleList()
            self.time_conv_x_modules = nn.ModuleList()
            for i in range(n_layers):
                self.time_conv_modules.append(TimeConv(hidden_nf, hidden_nf, num_modes, activation, with_nin=False))
                self.time_conv_x_modules.append(TimeConv_x(2, 2, num_modes, activation, with_nin=False))

        self.to(self.device)

    def forward(self, x, h, edge_index, edge_fea, v=None, loc_mean=None):  # [BN, H]

        T = self.num_timesteps

        num_nodes = h.shape[0]
        num_edges = edge_index[0].shape[0]

        cumsum = torch.arange(0, T).to(self.device) * num_nodes
        cumsum_nodes = cumsum.repeat_interleave(num_nodes, dim=0)
        cumsum_edges = cumsum.repeat_interleave(num_edges, dim=0)

        time_emb = get_timestep_embedding(torch.arange(T).to(x), embedding_dim=self.time_emb_dim, max_positions=10000)  # [T, H_t]
        h = h.unsqueeze(0).repeat(T, 1, 1)  # [T, BN, H]
        time_emb = time_emb.unsqueeze(1).repeat(1, num_nodes, 1)  # [T, BN, H_t]
        h = torch.cat((h, time_emb), dim=-1)  # [T, BN, H+H_t]
        h = h.view(-1, h.shape[-1])  # [T*BN, H+H_t]

        h = self.embedding(h)
        x = x.repeat(T, 1)
        loc_mean = loc_mean.repeat(T, 1)
        edges_0 = edge_index[0].repeat(T) + cumsum_edges
        edges_1 = edge_index[1].repeat(T) + cumsum_edges
        edge_index = [edges_0, edges_1]
        v = v.repeat(T, 1)

        edge_fea = edge_fea.repeat(T, 1)

        for i in range(self.n_layers):
            if self.use_time_conv:
                time_conv = self.time_conv_modules[i]
                h = time_conv(h.view(T, num_nodes, self.hidden_nf)).view(T * num_nodes, self.hidden_nf)
                x_translated = x - loc_mean
                time_conv_x = self.time_conv_x_modules[i]
                X = torch.stack((x_translated, v), dim=-1)
                temp = time_conv_x(X.view(T, num_nodes, 3, 2))
                x = temp[..., 0].view(T * num_nodes, 3) + loc_mean
                v = temp[..., 1].view(T * num_nodes, 3)

            x, v, h = self.layers[i](x, h, edge_index, edge_fea, v=v)
        return (x, v, h) if v is not None else (x, h)


class SEGNO(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=4, coords_weight=1.0,
                 recurrent=False, norm_diff=False, tanh=False, invariant=True, norm_vel=True, emp=True):
        super(SEGNO, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.invariant = invariant
        self.norm_vel = norm_vel
        self.emp = emp
        self.sigmoid = nn.Sigmoid()
        self.forget = nn.Sequential(nn.Linear(hidden_nf + 3, 1)) if invariant else nn.Sequential(
            nn.Linear(hidden_nf + 6, 1))
        self.module = SEGNO_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf,
                                n_layers=n_layers,
                                act_fn=act_fn, coords_weight=coords_weight, recurrent=recurrent,
                                norm_diff=norm_diff, tanh=tanh, norm_vel=norm_vel)

        self.to(self.device)

    def forward(self, his, x, edges, v, edge_attr):
        h = self.embedding(his)
        for i in range(self.n_layers):
            h, x, v, _ = self.module(h, edges, x, v, v, edge_attr=edge_attr)

        return x
class SNorm(nn.Module):
    def __init__(self,  channels):
        super(SNorm, self).__init__()
        self.beta = nn.Parameter(torch.zeros(channels))
        self.gamma = nn.Parameter(torch.ones(channels))
        self.weights = nn.Parameter(torch.randn(channels).sigmoid())  # 可学习权重
        self.weights2 = nn.Parameter(torch.randn(channels))  # 可学习权重

    def forward(self, x):
        x_norm = (x - x.mean(2, keepdims=True)) / \
            (x.var(2, keepdims=True, unbiased=True) + 0.00001) ** 0.5

        # 时间位移向量 (Δt旋转协变)
        x_norm_e = x_norm[:, :, None] -x_norm[:, None] # [batch, T, T, N, 3]
        x_norm_change = torch.einsum('t,btunc->bunc', self.weights, x_norm_e-x_norm_e[-1])
        x_norm = x_norm_change + x_norm[-1]

        out = x_norm * self.gamma.view(1, -1, 1, 1) + \
            self.beta.view(1, -1, 1, 1)


        return out


class TNorm(nn.Module):
    def __init__(self,  num_nodes, channels, track_running_stats=True, momentum=0.1):
        super(TNorm, self).__init__()
        self.track_running_stats = track_running_stats
        self.beta = nn.Parameter(torch.zeros(1, channels, num_nodes, 1))
        self.gamma = nn.Parameter(torch.ones(1, channels, num_nodes, 1))
        self.register_buffer(
            'running_mean', torch.zeros(1, channels, num_nodes, 1))
        self.register_buffer(
            'running_var', torch.ones(1, channels, num_nodes, 1))
        self.weights3 = nn.Parameter(torch.randn(channels).sigmoid())  # 可学习权重
        self.weights4 = nn.Parameter(torch.randn(channels))  # 可学习权重
        self.momentum = momentum


    def forward(self, x):

        if self.track_running_stats:
            mean = x.mean((0, 3), keepdims=True)
            var = x.var((0, 3), keepdims=True, unbiased=False)
            if self.training:
                n = x.shape[3] * x.shape[0]
                with torch.no_grad():
                    self.running_mean = self.momentum * mean + \
                        (1 - self.momentum) * self.running_mean
                    self.running_var = self.momentum * var * n / \
                        (n - 1) + (1 - self.momentum) * self.running_var
            else:
                mean = self.running_mean
                var = self.running_var
        else:
            mean = x.mean((3), keepdims=True)
            var = x.var((3), keepdims=True, unbiased=True)
        x = (x - mean) / (var + 0.00001) ** 0.5
        # 时间位移向量 (Δt旋转协变)
        x_norm = (x - x.mean(2, keepdims=True)) / \
                 (x.var(2, keepdims=True, unbiased=True) + 0.00001) ** 0.5
        x_norm_e = x_norm[:, :, None] - x_norm[:, None]  # [batch, T, T, N, 3]
        x_norm_change = torch.einsum('t,btunc->bunc', self.weights3, x_norm_e-x_norm_e[-1])
        x_norm = x_norm_change  +x_norm[-1]
        out = x_norm * self.gamma + self.beta

        return out
#
#
# class stSEGNO(nn.Module):
#     def __init__(self, in_node_nf, in_edge_nf, hidden_nf, st, device='cpu', act_fn=nn.SiLU(), n_layers=4,
#                  coords_weight=1.0,
#                  recurrent=False, norm_diff=False, tanh=False, invariant=True, norm_vel=True, emp=True, mol='atat',
#                  n_nodes=None, batch_size=1):
#         """
#         stSEGNO 模型构造函数。
#
#         参数:
#             ... (其他参数与之前相同) ...
#             n_nodes (int, optional): 系统的节点数（原子数）。如果为None，则根据`mol`参数推断。
#             batch_size (int): 训练/推理时使用的批大小。用于初始化TNorm层的维度。默认为1。
#         """
#         super(stSEGNO, self).__init__()
#         self.hidden_nf = hidden_nf
#         self.device = device
#         self.n_layers = n_layers
#         self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
#         self.invariant = invariant
#         self.norm_vel = norm_vel
#         self.emp = emp
#         self.mol = mol
#         self.st_bool = st
#         self.sigmoid = nn.Sigmoid()
#         self.forget = nn.Sequential(nn.Linear(hidden_nf + 3, 1)) if invariant else nn.Sequential(
#             nn.Linear(hidden_nf + 6, 1))
#         self.module = SEGNO_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf,
#                                 n_layers=n_layers,
#                                 act_fn=act_fn, coords_weight=coords_weight, recurrent=recurrent,
#                                 norm_diff=norm_diff, tanh=tanh, norm_vel=norm_vel)
#
#         self.snorm_bool = True
#         self.tnorm_bool = True
#         num_past = 1
#
#         # 确定节点数 n_nodes
#         if n_nodes is not None:
#             # 优先使用用户直接传入的 n_nodes
#             self.n_nodes = n_nodes
#         else:
#             # 根据 mol 字符串映射，与之前逻辑一致，但更清晰
#             mol_to_nodes = {
#                 'nhme': 42,
#                 'dha': 56,
#                 'atat': 60,
#                 'stachyose': 87,
#                 'atatcgcg': 118,
#                 'buckyball': 148,
#                 'nanotube': 370,
#             }
#             if mol in mol_to_nodes:
#                 self.n_nodes = mol_to_nodes[mol]
#             else:
#                 # 如果未提供 n_nodes 且 mol 不在已知映射中，报错或设置默认值。
#                 # 这里选择报错以提示用户，提高代码健壮性。
#                 raise ValueError(f"Unknown molecule type '{mol}'. Please provide the 'n_nodes' parameter explicitly.")
#
#         # 关键改进：使用传入的 batch_size 参数，而非硬编码的 100
#         self.batch_size = batch_size
#
#         # 注意：这里不再需要硬编码的 `batch_size = 100` 这行
#
#         self.weights1 = nn.Parameter(torch.randn(5 * num_past).sigmoid())
#         self.weights2 = nn.Parameter(torch.randn(5 * num_past).sigmoid())
#         self.weights3 = nn.Parameter(torch.randn(num_past).sigmoid())
#
#         if self.snorm_bool:
#             self.sn = nn.ModuleList()
#         if self.tnorm_bool:
#             self.tn = nn.ModuleList()
#             self.tn2 = nn.ModuleList()
#             # 关键改进：使用 self.n_nodes 和 self.batch_size 动态计算 TNorm 的输入维度
#             # 这确保了归一化层能适应任意批大小的输入
#             self.tn.append(TNorm(self.n_nodes * self.batch_size, num_past))
#             self.tn.append(TNorm(self.n_nodes * self.batch_size, num_past))
#
#         if self.snorm_bool:
#             self.sn.append(SNorm(num_past))
#             self.sn.append(SNorm(num_past))
#
#         self.encoder = nn.Sequential(
#             *[MultiLayerPerceptron(5 * num_past, 20) for _ in range(1)])
#
#         self.encoder2 = nn.Sequential(
#             *[MultiLayerPerceptron(5 * num_past, 120) for _ in range(1)])
#
#         self.decoder = nn.Sequential(
#             *[MultiLayerPerceptron2(5 * num_past, num_past) for _ in range(1)])
#
#         self.to(self.device)
#
#     def forward(self, his, x, edges, v, edge_attr):
#         h = self.embedding(his)
#         if self.st_bool:
#             h = h.unsqueeze(0).unsqueeze(0)
#             x_list = []
#             x_list.append(h)
#             b, c, n, t = h.shape
#             if self.tnorm_bool:
#                 x_tnorm = self.tn[0](h)
#                 x_list.append(x_tnorm)
#
#                 x_tnorm2 = self.tn[1](h)
#                 x_list.append(x_tnorm2)
#
#             if self.snorm_bool:
#                 x_snorm = self.sn[0](h)
#                 x_list.append(x_snorm)
#
#                 x_snorm2 = self.sn[1](h)
#                 x_list.append(x_snorm2)
#
#             x_new = torch.cat(x_list, dim=1)
#             for i in range(1):
#                 x_norm1 = self.encoder(x_new)
#
#                 x1 = torch.sigmoid(x_norm1)
#                 x_norm2 = self.encoder2(x_new)
#
#                 x2 = torch.relu(x_norm2)
#                 x_new = torch.tanh(x_new)
#                 x3 = x1 + x2 + x_new
#                 residual = self.decoder(x3)
#
#                 h = h + residual
#
#             h = h.squeeze(0).squeeze(0)
#
#         for i in range(self.n_layers):
#             h, x, v, _ = self.module(h, edges, x, v, v, edge_attr=edge_attr)
#
#         return x
class stSEGNO(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf,st, device='cpu', act_fn=nn.SiLU(), n_layers=4, coords_weight=1.0,
                 recurrent=False, norm_diff=False, tanh=False, invariant=True, norm_vel=True, emp=True, mol='atat'):
        super(stSEGNO, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.invariant = invariant
        self.norm_vel = norm_vel
        self.emp = emp
        self.mol = mol
        self.st_bool = st
        self.sigmoid = nn.Sigmoid()
        self.forget = nn.Sequential(nn.Linear(hidden_nf + 3, 1)) if invariant else nn.Sequential(
            nn.Linear(hidden_nf + 6, 1))
        self.module = SEGNO_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf,
                                n_layers=n_layers,
                                act_fn=act_fn, coords_weight=coords_weight, recurrent=recurrent,
                                norm_diff=norm_diff, tanh=tanh, norm_vel=norm_vel)

        self.snorm_bool = True
        self.tnorm_bool = True
        num_past = 1
        if (self.mol == 'nhme'):
            n_nodes = 42
        elif (self.mol == 'dha'):
            n_nodes = 56
        elif (self.mol == 'atat'):
            n_nodes = 60
        elif (self.mol == 'stachyose'):
            n_nodes = 87
        elif (self.mol == 'atatcgcg'):
            n_nodes = 118
        elif (self.mol == 'buckyball'):
            n_nodes = 148
        elif (self.mol == 'nanotube'):
            n_nodes = 370
        # nhme
        # dha
        # atat        √
        # stachyose   √
        # atatcgcg    √
        # buckyball   √
        # nanotube
        batch_size = 100
        self.weights1 = nn.Parameter(torch.randn(5 * num_past).sigmoid())
        self.weights2 = nn.Parameter(torch.randn(5 * num_past).sigmoid())
        self.weights3 = nn.Parameter(torch.randn(num_past).sigmoid())

        if self.snorm_bool:
            self.sn = nn.ModuleList()
        if self.tnorm_bool:
            self.tn = nn.ModuleList()
            self.tn2 = nn.ModuleList()
            self.tn.append(TNorm(n_nodes * batch_size, num_past))
            self.tn.append(TNorm(n_nodes * batch_size, num_past))

            # self.tn2.append(TNorm(6000, 10))
            # self.tn2.append(TNorm(6000, 10))
            # self.tn.append(TNorm(1300, 10))

        if self.snorm_bool:
            self.sn.append(SNorm(num_past))
            self.sn.append(SNorm(num_past))
            # self.sn.append(SNorm(10))
        self.encoder = nn.Sequential(
            *[MultiLayerPerceptron(5 * num_past, 20) for _ in range(1)])

        self.encoder2 = nn.Sequential(
            *[MultiLayerPerceptron(5 * num_past, 120) for _ in range(1)])

        self.decoder = nn.Sequential(
            *[MultiLayerPerceptron2(5 * num_past, num_past) for _ in range(1)])

        self.to(self.device)

    def forward(self, his, x, edges, v, edge_attr):
        h = self.embedding(his)
        if self.st_bool:
            h = h.unsqueeze(0).unsqueeze(0)
            x_list = []
            x_list.append(h)
            # x_list.append(time_embedding)
            b, c, n, t = h.shape
            if self.tnorm_bool:
                x_tnorm = self.tn[0](h)
                x_list.append(x_tnorm)

                x_tnorm2 = self.tn[1](h)
                x_list.append(x_tnorm2)

            if self.snorm_bool:
                x_snorm = self.sn[0](h)
                x_list.append(x_snorm)

                x_snorm2 = self.sn[1](h)
                x_list.append(x_snorm2)

            x_new = torch.cat(x_list, dim=1)
            for i in range(1):
                x_norm1 = self.encoder(x_new)

                x1 = torch.sigmoid(x_norm1)
                # x1 = self.telu(x_norm1)
                x_norm2 = self.encoder2(x_new)

                x2 = torch.relu(x_norm2)
                # x1 = torch.exp(x1)
                # x2 = torch.exp(x2)
                x_new = torch.tanh(x_new)
                x3 = x1 + x2 + x_new
                residual = self.decoder(x3)

                h = h + residual

            h = h.squeeze(0).squeeze(0)

        for i in range(self.n_layers):
            h, x, v, _ = self.module(h, edges, x, v, v, edge_attr=edge_attr)

        return x