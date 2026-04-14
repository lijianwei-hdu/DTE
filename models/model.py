from tkinter.filedialog import SaveAs
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import math
from models.gcl import E_GCL_AT, E_GCL, GCL
from models.layer import AGLTSA
from transformer.Models import Encoder
from einops import rearrange
from models.mlp import MultiLayerPerceptron
from models.mlp2 import MultiLayerPerceptron2

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F



class MolecularSNorm(nn.Module):
    """
    面向分子运动预测的空间归一化模块
    针对特征形状: (num_past, b*n_node, c)
    """

    def __init__(self, channels, num_nodes):
        super(MolecularSNorm, self).__init__()
        self.num_nodes = num_nodes
        # 可学习参数：每个通道的缩放和偏置
        self.beta = nn.Parameter(torch.zeros(1, 1, channels))  # 形状: (1, 1, c)
        self.gamma = nn.Parameter(torch.ones(1, 1, channels))  # 形状: (1, 1, c)

        # 分子级别的空间统计信息
        self.molecule_beta = nn.Parameter(torch.zeros(1, num_nodes, channels))  # 每个分子的空间偏置
        self.molecule_gamma = nn.Parameter(torch.ones(1, num_nodes, channels))  # 每个分子的空间缩放

    def forward(self, x):
        """
        输入x形状: (num_past, b*n_node, c)
        """
        num_past, batch_nodes, channels = x.shape
        batch_size = batch_nodes // self.num_nodes

        # 重塑为便于分子级别处理的形状: (num_past, batch_size, num_nodes, c)
        x_reshaped = x.view(num_past, batch_size, self.num_nodes, channels)

        # 空间归一化: 在每个时间步上，对每个batch中的不同节点进行归一化
        # 计算每个分子在不同时间步的空间统计量
        x_mean = x_reshaped.mean(dim=2, keepdim=True)  # 沿节点维度求平均: (num_past, batch_size, 1, c)
        x_var = x_reshaped.var(dim=2, keepdim=True, unbiased=True)  # 沿节点维度求方差

        # 空间归一化
        x_norm = (x_reshaped - x_mean) / (x_var + 1e-6) ** 0.5

        # 应用可学习参数
        # 全局空间参数
        x_norm = x_norm * self.gamma.view(1, 1, 1, -1) + self.beta.view(1, 1, 1, -1)
        # 分子特定空间参数
        x_norm = x_norm * self.molecule_gamma.view(1, 1, self.num_nodes, -1) + \
                 self.molecule_beta.view(1, 1, self.num_nodes, -1)

        # 恢复原始形状
        out = x_norm.view(num_past, batch_size * self.num_nodes, channels)
        return out


class MolecularTNorm(nn.Module):
    """
    面向分子运动预测的时间归一化模块
    针对特征形状: (num_past, b*n_node, c)
    """

    def __init__(self, num_nodes, channels, track_running_stats=True, momentum=0.1):
        super(MolecularTNorm, self).__init__()
        self.num_nodes = num_nodes
        self.track_running_stats = track_running_stats
        self.momentum = momentum

        # 可学习参数
        self.beta = nn.Parameter(torch.zeros(1, num_nodes, channels))  # 形状: (1, n_node, c)
        self.gamma = nn.Parameter(torch.ones(1, num_nodes, channels))  # 形状: (1, n_node, c)

        # 运行统计量 - 针对每个分子的时间模式
        if track_running_stats:
            self.register_buffer('running_mean', torch.zeros(1, num_nodes, channels))
            self.register_buffer('running_var', torch.ones(1, num_nodes, channels))
            self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer('running_mean', None)
            self.register_buffer('running_var', None)
            self.register_buffer('num_batches_tracked', None)

    def forward(self, x):
        """
        输入x形状: (num_past, b*n_node, c)
        """
        num_past, batch_nodes, channels = x.shape
        batch_size = batch_nodes // self.num_nodes

        # 重塑为: (num_past, batch_size, num_nodes, c)
        x_reshaped = x.view(num_past, batch_size, self.num_nodes, channels)

        if self.track_running_stats:
            # 计算当前批次的统计量: 沿时间维度(num_past)和批次维度(batch_size)
            if self.training:
                # 训练模式: 计算当前批次统计量
                mean = x_reshaped.mean(dim=(0, 1), keepdim=True)  # (1, 1, num_nodes, c)
                var = x_reshaped.var(dim=(0, 1), keepdim=True, unbiased=False)  # (1, 1, num_nodes, c)

                # 更新运行统计量
                with torch.no_grad():
                    self.running_mean = (1 - self.momentum) * self.running_mean + \
                                        self.momentum * mean.squeeze(0)  # (1, num_nodes, c)
                    self.running_var = (1 - self.momentum) * self.running_var + \
                                       self.momentum * var.squeeze(0)  # (1, num_nodes, c)
                    self.num_batches_tracked += 1
            else:
                # 评估模式: 使用运行统计量
                mean = self.running_mean.unsqueeze(0).unsqueeze(0)  # (1, 1, num_nodes, c)
                var = self.running_var.unsqueeze(0).unsqueeze(0)  # (1, 1, num_nodes, c)
        else:
            # 不使用运行统计量: 计算当前统计量
            mean = x_reshaped.mean(dim=0, keepdim=True)  # 沿批次维度: (1, batch_size, num_nodes, c)
            var = x_reshaped.var(dim=0, keepdim=True, unbiased=True)

        # 时间归一化
        x_norm = (x_reshaped - mean) / (var + 1e-6) ** 0.5

        # 应用可学习参数
        out = x_norm * self.gamma.view(1, 1, self.num_nodes, -1) + \
              self.beta.view(1, 1, self.num_nodes, -1)

        # 恢复原始形状
        out = out.view(num_past, batch_size * self.num_nodes, channels)
        return out
#Non-equivariant STAG
class PositionalEncoding(nn.Module):
    def __init__(self, d_model,dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, None, :]
        return self.dropout(x)



  
class SpatialBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes):
        super(SpatialBlock, self).__init__()

        self.Theta1 = nn.Parameter(torch.FloatTensor(in_channels, out_channels))

        self.batch_norm = nn.BatchNorm2d(num_nodes)
        self.reset_parameters()

    def reset_parameters(self):
        stdv1 = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv1, stdv1)


    def forward(self, X, A_hat):
        lfs1 = torch.einsum("ij,kjlm->kilm", [A_hat, X])
        t1 = F.relu(torch.matmul(lfs1, self.Theta1))

        return self.batch_norm(t1)


class STAG(nn.Module):

    def __init__(self, num_nodes, num_features, num_timesteps_input,
                 num_timesteps_output, out_dim=3):
        super(STAG, self).__init__()
        self.spatial = SpatialBlock(in_channels=num_features, out_channels=8,num_nodes=num_nodes)

        self.encoder = Encoder(n_layers=2, n_head=4, d_k=2, d_v=2,d_model=8,
                                 d_inner=12,  dropout=0.1, n_position=num_timesteps_input, scale_emb=False)
        
        self.theta= nn.Parameter(torch.FloatTensor(num_timesteps_input * 8, num_timesteps_output*out_dim))

        self.reset_parameters()

    def reset_parameters(self):
        self.theta.data.uniform_(-1, 1)

    def forward(self, A, X):

        out1 = self.spatial(X, A)#[N, 245, 36, 8]
        out2 = self.encoder(src_seq=out1.reshape(-1,out1.shape[2],out1.shape[3]), src_mask=None, return_attns=False)[0]
        out3=torch.matmul(out2.reshape(out2.shape[0],-1), self.theta)
        return out3


class EGNN(nn.Module):
    def __init__(self,num_past, num_future, in_node_nf, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=4, coords_weight=1.0):
        super(EGNN, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers

        self.num_past=num_past
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.TimeEmbedding = nn.Embedding(num_past, self.hidden_nf)
        self.PosEmbedding = PositionalEncoding(hidden_nf, max_len=num_past)
        self.theta= nn.Parameter(torch.FloatTensor(num_future, num_past))
        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, E_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf, nodes_att_dim=0,
                                                act_fn=act_fn, recurrent=True, coords_weight=coords_weight))
        
        self.reset_parameters()
        self.to(self.device)
        

    def reset_parameters(self):
        self.theta.data.uniform_(-1, 1)



    def forward(self, h, x, edges, edge_attr):
        h = self.embedding(h.unsqueeze(0).repeat(x.shape[0],1,1))
        time_embedding = self.TimeEmbedding(torch.arange(self.num_past).to(self.device)).unsqueeze(1)
        h = h + time_embedding
        # h = self.PosEmbedding(h)

        permute = lambda x: x.permute(1, 0, 2)
        h, x = map(permute, [h, x])
        edge_attr = edge_attr.unsqueeze(1).repeat(1,h.shape[1],1)

        for i in range(0, self.n_layers):
            h, x = self._modules["gcl_%d" % i](h, x, edges, edge_attr, None)


        x = permute(x)
        ### only one frame
        if x.shape[0]==1:
            x_hat=x.squeeze(0)
        else:
            x_hat=torch.einsum("ij,jkt->ikt", torch.softmax(self.theta,dim=1),x).squeeze(0)
        return x_hat



class ESTAG(nn.Module):
    def __init__(self,  num_past, num_future, in_node_nf, in_edge_nf, hidden_nf, fft, eat, device, n_layers, n_nodes, nodes_att_dim=0,
                act_fn=nn.SiLU(), coords_weight=1.0, with_mask=False, tempo=True, filter=True):
        super(ESTAG, self).__init__()
        self.hidden_nf = hidden_nf
        self.fft = fft
        self.eat = eat
        self.device = device
        self.n_layers = n_layers
        self.n_nodes=n_nodes
        self.num_past = num_past
        self.tempo = tempo
        self.filter = filter
        
        self.TimeEmbedding = nn.Embedding(num_past, self.hidden_nf)
        self.PosEmbedding = PositionalEncoding(hidden_nf, max_len=num_past)
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)

        for i in range(n_layers):
            self.add_module("egcl_%d" % (i*2+1), E_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf, nodes_att_dim=nodes_att_dim,
                                                act_fn=act_fn, recurrent=True, coords_weight=coords_weight, norm_diff=True, clamp=True))
            if self.eat:
                self.add_module("egcl_at_%d" % (i*2+2), E_GCL_AT(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf,
                                                act_fn=act_fn, recurrent=True, coords_weight=coords_weight, with_mask=with_mask))
        self.theta= nn.Parameter(torch.FloatTensor(num_future, num_past))

        self.attn_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

        self.reset_parameters()
        self.to(self.device)
        

    def reset_parameters(self):
        self.theta.data.uniform_(-1, 1)
        #O init
        self.theta.data*=0
        
        
    
    def FFT(self, h, x, n_nodes, edges):
        x_ = rearrange(x, 't (b n) d -> t b n d', n=n_nodes)
        x_bar = torch.mean(x_, dim=-2, keepdim=True)
        x_norm = x_ - x_bar
        x_norm = rearrange(x_norm, 't b n d -> (b n) d t')
        
        ### (b*n_node, 3, num_past)
        F = torch.fft.fftn(x_norm, dim=-1)

        ### (b*n_node, num_past-1)
        if self.filter:
            attn_val = self.attn_mlp(h[1:]).squeeze(-1).transpose(0, 1)
        else:
            # (b*n_node,), broadcast
            attn_val = torch.ones(h.shape[1], device=h.device).unsqueeze(-1)

        F = F[..., 1:]
        F_i = F[edges[0]]
        F_j = F[edges[1]]


        ## (n_egde, num_past-1)
        edge_attr = torch.abs(torch.sum(torch.conj(F_i) * F_j, dim=-2))
        
        edge_attr = edge_attr * (attn_val[edges[0]] * attn_val[edges[1]])

        edge_attr_norm = edge_attr / (torch.sum(edge_attr, dim=-1, keepdim=True)+1e-9)

        ### (b*n_node, num_past-1)
        Fs = torch.abs(torch.sum(F**2, dim=-2))
        
        Fs = Fs * attn_val

        Fs_norm = Fs / (torch.sum(Fs, dim=-1, keepdim=True)+1e-9)
        return edge_attr_norm, Fs_norm


    def forward(self, h, x, edges, edge_attr):
        """parameters
            h: (b*n_node, 1)
            x: (num_past, b*n_node, 3)
            edges: (2, n_edge)
            edge_attr: (n_edge, 3)
        """ 

        ### (num_past, b*n_node, hidden_nf)
        h = self.embedding(h.unsqueeze(0).repeat(x.shape[0],1,1))
        
        time_embedding = self.TimeEmbedding(torch.arange(self.num_past).to(self.device)).unsqueeze(1)
        h = h + time_embedding
        # h = self.PosEmbedding(h)

        Fs=None
        if self.fft:
            ### (n_edge, num_past-1), (b*n_node, num_past-1)
            edge_attr, Fs = self.FFT(h, x, self.n_nodes, edges=edges)
        

        permute = lambda x: x.permute(1, 0, 2)
        h, x = map(permute, [h, x])
        if Fs is not None: Fs = Fs.unsqueeze(1).repeat(1,h.shape[1],1)
        edge_attr = edge_attr.unsqueeze(1).repeat(1,h.shape[1],1)

        for i in range(self.n_layers):
            h, x = self._modules["egcl_%d" % (i*2+1)](h, x, edges, edge_attr, Fs)

            if self.eat:
                h, x = self._modules["egcl_at_%d" % (i*2+2)](h, x)

        x = permute(x)
        if self.tempo:
            x_hat=torch.einsum("ij,jkt->ikt", self.theta,x-x[-1].unsqueeze(0)).squeeze(0)+x[-1]
        else:
            x_hat=torch.einsum("ij,jkt->ikt", torch.softmax(self.theta,dim=1),x).squeeze(0)

        return x_hat



def cal_similarity_fourier(fourier_features):
    similarity=torch.abs(torch.mm(torch.conj(fourier_features), fourier_features.t()))
    return similarity


# 定义一个简单的1D因果卷积层（也可使用2D因果卷积处理时空数据）
class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(CausalConv1d, self).__init__()
        # 计算左侧填充量以保持输出长度不变并实现因果性
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )

    def forward(self, x):
        x = self.conv(x)
        # 截取右侧部分，去除因左填充而多出的未来信息，确保严格因果性
        return x[:, :, :-self.conv.padding[0]] if self.conv.padding[0] > 0 else x


class normESTAG10_18(nn.Module):
    def __init__(self, num_past, num_future, in_node_nf, in_edge_nf, hidden_nf, fft, eat, device, n_layers, n_nodes,total_atoms,
                 batch_size,snorm_bool,tnorm_bool,layer1,layer2,layer3, nodes_att_dim=0,
                 act_fn=nn.SiLU(), coords_weight=1.0, with_mask=False, tempo=True, filter=True):

        super(normESTAG10_18, self).__init__()
        self.hidden_nf = hidden_nf
        self.fft = fft
        self.eat = eat
        self.device = device
        self.n_layers = n_layers
        self.n_nodes = n_nodes
        self.num_past = num_past
        self.tempo = tempo
        self.filter = filter
        self.layer1 = layer1
        self.layer2 = layer2
        self.layer3 = layer3
        self.TimeEmbedding = nn.Embedding(num_past, self.hidden_nf)
        self.PosEmbedding = PositionalEncoding(hidden_nf, max_len=num_past)
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)

        for i in range(n_layers):
            self.add_module("egcl_%d" % (i * 2 + 1),
                            E_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf,
                                  nodes_att_dim=nodes_att_dim,
                                  act_fn=act_fn, recurrent=True, coords_weight=coords_weight, norm_diff=True,
                                  clamp=True))
            if self.eat:
                self.add_module("egcl_at_%d" % (i * 2 + 2),
                                E_GCL_AT(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=in_edge_nf,
                                         act_fn=act_fn, recurrent=True, coords_weight=coords_weight,
                                         with_mask=with_mask))
        self.theta = nn.Parameter(torch.FloatTensor(num_future, num_past))

        self.attn_mlp = nn.Sequential(
            nn.Linear(hidden_nf, 1),
            nn.Sigmoid())
        self.snorm_bool = snorm_bool
        self.tnorm_bool = tnorm_bool

        if self.snorm_bool:
            self.sn = nn.ModuleList()
        if self.tnorm_bool:
            self.tn = nn.ModuleList()
            for _ in range(layer1):
                self.tn.append(MolecularTNorm(n_nodes, hidden_nf))

        if self.snorm_bool:
            for _ in range(layer1):
                self.sn.append(MolecularSNorm(hidden_nf,n_nodes))

            # self.sn.append(SNorm(10))
        block_num = 1
        if self.tnorm_bool:
            block_num += self.layer1  # 添加 TNorm 层数
        if self.snorm_bool:
            block_num += self.layer1  # 添加 SNorm 层数

        self.weights1 = nn.Parameter(torch.randn(block_num * num_past).sigmoid())
        self.weights2 = nn.Parameter(torch.randn(block_num * num_past).sigmoid())
        self.weights3 = nn.Parameter(torch.randn(num_past).sigmoid())
        self.encoder = nn.Sequential(
            *[MultiLayerPerceptron(block_num * num_past, 32) for _ in range(layer2)])

        self.encoder2 = nn.Sequential(
            *[MultiLayerPerceptron(block_num* num_past, 128) for _ in range(layer3)])

        self.decoder = nn.Sequential(
            *[MultiLayerPerceptron2(block_num * num_past, num_past) for _ in range(1)])

        self.reset_parameters()
        self.to(self.device)

    def reset_parameters(self):
        self.theta.data.uniform_(-1, 1)
        # O init
        self.theta.data *= 0

    def FFT(self, h, x, n_nodes, edges):
        x_ = rearrange(x, 't (b n) d -> t b n d', n=n_nodes)
        x_bar = torch.mean(x_, dim=-2, keepdim=True)
        x_norm = x_ - x_bar
        x_norm = rearrange(x_norm, 't b n d -> (b n) d t')

        ### (b*n_node, 3, num_past)
        F = torch.fft.fftn(x_norm, dim=-1)

        ### (b*n_node, num_past-1)
        if self.filter:
            attn_val = self.attn_mlp(h[1:]).squeeze(-1).transpose(0, 1)
        else:
            # (b*n_node,), broadcast
            attn_val = torch.ones(h.shape[1], device=h.device).unsqueeze(-1)

        F = F[..., 1:]
        F_i = F[edges[0]]
        F_j = F[edges[1]]

        ## (n_egde, num_past-1)
        edge_attr = torch.abs(torch.sum(torch.conj(F_i) * F_j, dim=-2))

        edge_attr = edge_attr * (attn_val[edges[0]] * attn_val[edges[1]])

        edge_attr_norm = edge_attr / (torch.sum(edge_attr, dim=-1, keepdim=True) + 1e-9)

        ### (b*n_node, num_past-1)
        Fs = torch.abs(torch.sum(F ** 2, dim=-2))

        Fs = Fs * attn_val

        Fs_norm = Fs / (torch.sum(Fs, dim=-1, keepdim=True) + 1e-9)
        return edge_attr_norm, Fs_norm

    def forward(self, h, x, edges, edge_attr):
        """parameters
            h: (b*n_node, 1)
            x: (num_past, b*n_node, 3)
            edges: (2, n_edge)
            edge_attr: (n_edge, 3)
        """

        ### (num_past, b*n_node, hidden_nf)
        h = self.embedding(h.unsqueeze(0).repeat(x.shape[0], 1, 1))

        time_embedding = self.TimeEmbedding(torch.arange(self.num_past).to(self.device)).unsqueeze(1)
        h = h + time_embedding
        # h = self.PosEmbedding(h)
        # # 新增
        # h = h.unsqueeze(0)
        h_list = []
        h_list.append(h)
        # x_list.append(time_embedding)
        # b, c, n, t = h.shape
        if self.tnorm_bool:
            for i in range(self.layer1):
               x_tnorm = self.tn[i](h)
               h_list.append(x_tnorm)
        if self.snorm_bool:
            for i in range(self.layer1):
                x_snorm = self.sn[i](h)
                h_list.append(x_snorm)
        # if self.tnorm_bool:
        x_new = torch.cat(h_list, dim=0)
        for i in range(1):
           x_norm1 = self.encoder(x_new)
           x1 = torch.sigmoid(x_norm1)

           x_norm2 = self.encoder2(x1)
           x2 = torch.relu(x_norm2)
           x3 = x_new+x1+x2
           residual = self.decoder(x3)
           h = h + residual

        Fs = None
        if self.fft:
            ### (n_edge, num_past-1), (b*n_node, num_past-1)
            edge_attr, Fs = self.FFT(h, x, self.n_nodes, edges=edges)

        permute = lambda x: x.permute(1, 0, 2)
        h, x = map(permute, [h, x])
        if Fs is not None: Fs = Fs.unsqueeze(1).repeat(1, h.shape[1], 1)
        edge_attr = edge_attr.unsqueeze(1).repeat(1, h.shape[1], 1)

        for i in range(self.n_layers):
            h, x = self._modules["egcl_%d" % (i * 2 + 1)](h, x, edges, edge_attr, Fs)

            if self.eat:
                h, x = self._modules["egcl_at_%d" % (i * 2 + 2)](h, x)

        x = permute(x)
        if self.tempo:
            x_hat = torch.einsum("ij,jkt->ikt", self.theta, x - x[-1].unsqueeze(0)).squeeze(0) + x[-1]
        else:
            x_hat = torch.einsum("ij,jkt->ikt", torch.softmax(self.theta, dim=1), x).squeeze(0)
        return x_hat



class GNN(nn.Module):
    def __init__(self, num_future, num_past, input_dim, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=4, attention=0, recurrent=False):
        super(GNN, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.num_past = num_past

        self.TimeEmbedding = nn.Embedding(num_past, self.hidden_nf)
        self.PosEmbedding = PositionalEncoding(hidden_nf, max_len=num_past)
        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_nf = in_edge_nf ,
                                              act_fn=act_fn, attention=attention, recurrent=recurrent))

        self.decoder = nn.Sequential(nn.Linear(hidden_nf, hidden_nf),
                              act_fn,
                              nn.Linear(hidden_nf,3))
        self.embedding = nn.Sequential(nn.Linear(input_dim, hidden_nf))

        self.theta= nn.Parameter(torch.FloatTensor(num_future, num_past))
        self.reset_parameters()
        self.to(self.device)
        

    def reset_parameters(self):
        self.theta.data.uniform_(-1, 1)


    def forward(self, nodes, edges, edge_attr=None):
        h = self.embedding(nodes)
        time_embedding = self.TimeEmbedding(torch.arange(self.num_past).to(self.device)).unsqueeze(1)
        h = h + time_embedding
        # h = self.PosEmbedding(h)
        
        for i in range(0, self.n_layers):
            h, _ = self._modules["gcl_%d" % i](h, edges, edge_attr=edge_attr)

        x = self.decoder(h)
        x_hat=torch.einsum("ij,jkt->ikt", torch.softmax(self.theta,dim=1),x).squeeze(0)

        return x_hat




class TimeBlock(nn.Module):
    """
    Neural network block that applies a temporal convolution to each node of
    a graph in isolation.
    """

    def __init__(self, in_channels, out_channels, kernel_size=2):
        """
        :param in_channels: Number of input features at each node in each time
        step.
        :param out_channels: Desired number of output channels at each node in
        each time step.
        :param kernel_size: Size of the 1D temporal kernel.
        """
        super(TimeBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))
        self.conv3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size))

    def forward(self, X):
        """
        :param X: Input data of shape (batch_size, num_nodes, num_timesteps,
        num_features=in_channels)
        :return: Output data of shape (batch_size, num_nodes,
        num_timesteps_out, num_features_out=out_channels)
        """
        # Convert into NCHW format for pytorch to perform convolutions.
        X = X.permute(0, 3, 1, 2)#100 13 10 6 -> 100 6 13 10  #100 13 8 16 #100 13 6 64 # 100 13 4 16

        ######## + -> *
        #100 64 13 9
        temp = self.conv1(X) * torch.sigmoid(self.conv2(X))

        out = F.relu(temp + self.conv3(X))
        # Convert back from NCHW to NHWC
        out = out.permute(0, 2, 3, 1)
        return out


class STGCNBlock(nn.Module):
    """
    Neural network block that applies a temporal convolution on each node in
    isolation, followed by a graph convolution, followed by another temporal
    convolution on each node.
    """

    def __init__(self, in_channels, spatial_channels, out_channels,
                 num_nodes):
        """
        :param in_channels: Number of input features at each node in each time
        step.
        :param spatial_channels: Number of output channels of the graph
        convolutional, spatial sub-block.
        :param out_channels: Desired number of output features at each node in
        each time step.
        :param num_nodes: Number of nodes in the graph.
        """
        super(STGCNBlock, self).__init__()
        self.temporal1 = TimeBlock(in_channels=in_channels,
                                   out_channels=out_channels)
        self.Theta1 = nn.Parameter(torch.FloatTensor(out_channels,
                                                     spatial_channels))
        self.temporal2 = TimeBlock(in_channels=spatial_channels,
                                   out_channels=out_channels)
        self.batch_norm = nn.BatchNorm2d(num_nodes)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv, stdv)

    def forward(self, X, A_hat):
        """
        :param X: Input data of shape (batch_size, num_nodes, num_timesteps,
        num_features=in_channels).
        :param A_hat: Normalized adjacency matrix.
        :return: Output data of shape (batch_size, num_nodes,
        num_timesteps_out, num_features=out_channels).
        """

        ### (b, n, t, c)
        t = self.temporal1(X)
        lfs = torch.einsum("ij,jklm->kilm", [A_hat, t.permute(1, 0, 2, 3)])
        # t2 = F.relu(torch.einsum("ijkl,lp->ijkp", [lfs, self.Theta1]))
        t2 = F.relu(torch.matmul(lfs, self.Theta1))
        t3 = self.temporal2(t2)
        return self.batch_norm(t3)
        # return t3


class STGCN(nn.Module):
    """
    Spatio-temporal graph convolutional network as described in
    https://arxiv.org/abs/1709.04875v3 by Yu et al.
    Input should have shape (batch_size, num_nodes, num_input_time_steps,
    num_features).
    """

    def __init__(self, num_nodes, num_features, num_timesteps_input, num_timesteps_output, out_dim, device):
        """
        :param num_nodes: Number of nodes in the graph.
        :param num_features: Number of features at each node in each time step.
        :param num_timesteps_input: Number of past time steps fed into the
        network.
        :param num_timesteps_output: Desired number of future time steps
        output by the network.
        """
        super(STGCN, self).__init__()

        self.device = device
        self.embedding = nn.Linear(num_features, 32)
        self.block1 = STGCNBlock(in_channels=32, out_channels=64,
                                 spatial_channels=32, num_nodes=num_nodes)
        self.block2 = STGCNBlock(in_channels=64, out_channels=64,
                                 spatial_channels=32, num_nodes=num_nodes)
        self.last_temporal = TimeBlock(in_channels=64, out_channels=64)
        

        #### 1 * 5 = 1 * (2 * 2 + 1)   (1 is kernel_size-1,    block1 -2  |  block2 -2  | last_temporal, -1)
        self.fully = nn.Linear((num_timesteps_input - 1 * 5) * 64,
                               num_timesteps_output*out_dim)


        self.theta= nn.Parameter(torch.FloatTensor(1, num_timesteps_output))
        self.reset_parameters()
        self.to(self.device)
        

    def reset_parameters(self):
        self.theta.data.uniform_(-1, 1)
        

    def forward(self, A_hat, X):
        """
        :param X: Input data of shape (batch_size, num_nodes, num_timesteps,
        num_features=in_channels).
        :param A_hat: Normalized adjacency matrix.
        """
        X = self.embedding(X)
        out1 = self.block1(X, A_hat)
        out2 = self.block2(out1, A_hat)
        out3 = self.last_temporal(out2)
        out4 = self.fully(out3.reshape((out3.shape[0], out3.shape[1], -1)))

        # x = rearrange(out4, 'b n (t d) -> t (b n) d', d=3)
        # x_hat=torch.einsum("ij,jkt->ikt", torch.softmax(self.theta,dim=1),x).squeeze(0)

        # return x_hat

        return out4



class AGLSTAN(nn.Module):
    ### embed_dim is d_e
    def __init__(self, num_nodes, batch_size, input_dim, output_dim, window, num_layers, filter_size, embed_dim, cheb_k):
        super(AGLSTAN, self).__init__()
        self.num_node = num_nodes
        self.batch_size = batch_size
        ### K
        self.input_dim = input_dim
        
        ### F
        self.output_dim = output_dim
        
        ### alpha
        self.window = window
        self.num_layers = num_layers
        self.filter_size = filter_size

        self.node_embeddings = nn.Parameter(torch.randn(self.num_node,embed_dim), requires_grad=True)

        self.encoder = AGLTSA(num_nodes, input_dim, output_dim, cheb_k,
                                embed_dim, num_nodes * self.output_dim, filter_size, num_layers)

        self.end_conv = nn.Conv2d(in_channels=self.window, out_channels=1, padding=(2, 2), kernel_size=(5, 5), bias=True)

    def forward(self, source):
        #source: B, T_1, N, D
        #target: B, T_2, N, D

        output = self.encoder(source, self.node_embeddings)   #B, T, N, hidden

        
        output = output.view(self.batch_size, self.window, self.num_node, -1)
        output = self.end_conv(output)

        return output.squeeze(1)