import numpy as np
import torch
import pickle as pkl
import os
import networkx as nx
from networkx.algorithms import tree


class MD17Dataset():
    """
    MD17 Dataset - 支持HEGNN和传统模型的统一数据集类
    整合了原有ESTAG格式和HEGNN格式的数据处理逻辑
    """

    def __init__(self, partition, max_samples, delta_frame, num_past, data_dir,
                 molecule_type, for_hegnn=False):
        """
        初始化MD17数据集

        Args:
            partition: 数据集分区 ('train', 'val', 'test')
            max_samples: 最大样本数
            delta_frame: 帧间隔
            num_past: 过去时间步数
            data_dir: 数据目录
            molecule_type: 分子类型
            for_hegnn: 是否为HEGNN模型准备数据格式
        """
        # 数据集分割比例
        train_par, val_par, test_par = 0.1, 0.05, 0.05
        full_dir = os.path.join(data_dir, molecule_type + '_dft.npz')
        split_dir = os.path.join(data_dir, molecule_type + '_split.pkl')

        # 加载原始数据
        data = np.load(full_dir)
        self.partition = partition
        self.molecule_type = molecule_type
        self.for_hegnn = for_hegnn
        self.num_past = num_past
        self.delta_frame = delta_frame

        # 位置数据 (所有帧, 原子数, 3)
        x = data['R']

        # 对苯分子进行中心化处理以避免数值不稳定性
        if molecule_type == 'benzene':
            x_mean = x.mean(axis=-2, keepdims=True)
            x = x - x_mean

        # 为HEGNN模型准备速度信息
        if for_hegnn:
            # 计算速度: v = Δx/Δt
            v = x[1:] - x[:-1]
            x = x[:-1]  # 速度计算导致帧数减少
        else:
            v = None
            x = x[:-1]  # 与原有逻辑保持一致

        # 加载或创建数据分割
        try:
            with open(split_dir, 'rb') as f:
                print('使用现有数据分割!')
                split = pkl.load(f)
        except FileNotFoundError:
            print('创建新的数据分割...')
            np.random.seed(100)
            _x = x[10000: -10000]

            # 创建训练/验证/测试分割
            train_idx = np.random.choice(np.arange(_x.shape[0]),
                                         size=int(train_par * _x.shape[0]),
                                         replace=False)
            flag = np.zeros(_x.shape[0])
            for idx in train_idx:
                flag[idx] = 1
            rest = [i for i in range(_x.shape[0]) if not flag[i]]
            val_idx = np.random.choice(rest, size=int(val_par * _x.shape[0]),
                                       replace=False)
            for idx in val_idx:
                flag[idx] = 1
            rest = [i for i in range(_x.shape[0]) if not flag[i]]
            test_idx = np.random.choice(rest, size=int(test_par * _x.shape[0]),
                                        replace=False)

            # 调整索引以考虑偏移
            train_idx = [idx + 10000 for idx in train_idx]
            val_idx = [idx + 10000 for idx in val_idx]
            test_idx = [idx + 10000 for idx in test_idx]

            split = (train_idx, val_idx, test_idx)

            # 保存分割信息
            with open(split_dir, 'wb') as f:
                pkl.dump(split, f)
            print('生成并保存新的数据分割!')

        # 根据分区选择索引
        if partition == 'train':
            st = split[0]
        elif partition == 'val':
            st = split[1]
        elif partition == 'test':
            st = split[2]
        else:
            raise NotImplementedError(f"未知的数据分区: {partition}")

        # 限制最大样本数
        st = st[:max_samples]

        # 原子序数处理
        z = data['z']
        print(f'分子原子序数: {z}')

        # 关键修改：HEGNN需要包含氢原子，传统模型过滤氢原子
        if for_hegnn:
            # HEGNN格式：包含所有原子（包括氢）
            self.original_z = z
            self.total_atoms = z.shape[0]
            print(f"HEGNN模式 - 包含氢原子，总原子数: {self.total_atoms}")
        else:
            # 传统模式：过滤氢原子 (z > 1)
            self.original_z = z
            x = x[:, z > 1, ...]
            if v is not None:
                v = v[:, z > 1, ...]
            z = z[z > 1]
            self.total_atoms = z.shape[0]
            print(f"传统模式 - 过滤氢原子，剩余原子数: {self.total_atoms}")

        self.x = x
        self.v = v  # 速度信息（仅HEGNN需要）

        print(f'加载 {len(st)} 个样本!')

        # 分子索引和节点数
        mole_idx = z
        n_node = mole_idx.shape[0]
        self.n_node = n_node

        # 构建分子图结构
        self._build_molecular_graph(mole_idx, n_node, x[0] if len(x) > 0 else None)

        # 准备训练数据
        self._prepare_training_data(st, for_hegnn)

        # 构建运动学约束配置（主要用于HEGNN）
        self.cfg = self._sample_kinematic_configuration()

    def _build_molecular_graph(self, mole_idx, n_node, reference_frame):
        """构建分子图结构和边属性"""
        _lambda = 1.6  # 原子间连接的距离阈值

        def calculate_distance(i, j, t):
            """计算原子i和j在时间t的距离"""
            return np.sqrt(np.sum((reference_frame[i] - reference_frame[j]) ** 2))

        # 初始化原子连接矩阵
        atom_edges = torch.zeros(n_node, n_node, dtype=torch.int)

        # 基于距离构建一级连接
        for i in range(n_node):
            for j in range(n_node):
                if i != j:
                    dist = calculate_distance(i, j, 0)
                    if dist < _lambda:
                        atom_edges[i][j] = 1

        # 二级连接（通过矩阵乘法）
        atom_edges2 = atom_edges @ atom_edges

        self.atom_edge = atom_edges
        self.atom_edge2 = atom_edges2

        # 构建边列表和边属性
        rows, cols = [], []
        edge_attr_list = []

        for i in range(n_node):
            for j in range(n_node):
                if i != j:
                    if self.atom_edge[i][j]:
                        rows.append(i)
                        cols.append(j)
                        # 边属性: [原子i类型, 原子j类型, 连接类型(1=直接连接)]
                        edge_attr_list.append([mole_idx[i], mole_idx[j], 1.])
                    elif self.atom_edge2[i][j]:
                        rows.append(i)
                        cols.append(j)
                        edge_attr_list.append([mole_idx[i], mole_idx[j], 2.])

        # 边信息和边属性
        self.edges = [rows, cols]
        self.edge_attr = torch.Tensor(np.array(edge_attr_list))

        # 构建所有可能的边（用于约束）
        self._build_possible_edges(mole_idx, n_node, reference_frame, _lambda)

        # 归一化邻接矩阵（用于图神经网络）
        self.A = self._get_normalized_adj(atom_edges + atom_edges2)

    def _build_possible_edges(self, mole_idx, n_node, reference_frame, _lambda):
        """构建所有可能的原子连接（用于运动学约束）"""
        all_edges = {}

        for i in range(n_node):
            for j in range(i + 1, n_node):
                dist = np.sqrt(np.sum((reference_frame[i] - reference_frame[j]) ** 2))
                if dist < _lambda:
                    idx_i, idx_j = mole_idx[i], mole_idx[j]
                    # 确保索引有序
                    if idx_i < idx_j:
                        idx_i, idx_j = idx_j, idx_i
                    edge_key = (idx_i, idx_j)
                    if edge_key in all_edges:
                        all_edges[edge_key].append([i, j])
                    else:
                        all_edges[edge_key] = [[i, j]]

        print("检测到的化学键:", all_edges)

        # 选择要保留的键类型（用于约束）
        conf_edges = []
        for key in all_edges:
            # 只考虑原子序数差不超过2的键（典型的化学键）
            # assert abs(key[0] - key[1]) <= 2
            conf_edges.extend(all_edges[key])

        print("用于约束的化学键:", conf_edges)
        self.conf_edges = conf_edges

    def _prepare_training_data(self, st, for_hegnn):
        """准备训练数据（位置和速度）"""
        x, v = self.x, self.v

        if for_hegnn:
            # HEGNN格式：单时间步位置和速度
            if self.num_past == 1:
                x_0 = x[st]
                v_0 = v[st] if v is not None else np.zeros_like(x[st])
            else:
                # 多时间步处理（简化版）
                x_0 = np.stack([x[k] for k in st])
                v_0 = np.stack([v[k] for k in st]) if v is not None else np.zeros_like(x_0)

            # 目标帧
            x_t = x[st + self.delta_frame * self.num_past]
            v_t = v[st + self.delta_frame * self.num_past] if v is not None else np.zeros_like(x_t)

            # 转换为Tensor
            self.x_0 = torch.Tensor(x_0)
            self.v_0 = torch.Tensor(v_0)
            self.x_t = torch.Tensor(x_t)
            self.v_t = torch.Tensor(v_t)

        else:
            # 传统格式：多时间步位置序列
            x_0 = np.stack([x[[k + i * self.delta_frame for i in range(self.num_past)]] for k in st])
            x_t = x[st + self.delta_frame * self.num_past]

            self.x_0 = torch.Tensor(x_0)
            self.x_t = torch.Tensor(x_t)
            if v is not None:
                self.v_0 = torch.Tensor(
                    np.stack([v[[k + i * self.delta_frame for i in range(self.num_past)]] for k in st]))
                self.v_t = torch.Tensor(v[st + self.delta_frame * self.num_past])

        # 分子索引和原子序数
        self.mole_idx = torch.Tensor(self.original_z if for_hegnn else
                                     self.original_z[self.original_z > 1])
        self.Z = torch.Tensor(self.original_z)  # 完整的原子序数（HEGNN需要）

    def _sample_kinematic_configuration(self):
        """采样运动学约束配置（主要用于HEGNN）"""
        cfg = {}
        mol_type = self.molecule_type

        # 根据不同分子类型定义刚性键约束
        if mol_type == 'benzene':
            cfg['Stick'] = [(0, 1), (2, 3), (4, 5)]
        elif mol_type == 'aspirin':
            cfg['Stick'] = [(0, 2), (1, 3), (5, 6), (7, 10), (11, 12)]
        elif mol_type == 'ethanol':
            cfg['Stick'] = [(0, 1)]
        elif mol_type == 'malonaldehyde':
            cfg['Stick'] = [(1, 2)]
        elif mol_type == 'naphthalene':
            cfg['Stick'] = [(0, 1), (2, 3), (4, 9), (5, 6), (7, 8)]
        elif mol_type == 'salicylic':
            cfg['Stick'] = [(0, 9), (1, 2), (4, 5), (6, 7)]
        elif mol_type == 'toluene':
            cfg['Stick'] = [(2, 3), (5, 6), (0, 1)]
        elif mol_type == 'uracil':
            cfg['Stick'] = [(0, 1), (3, 4)]
        else:
            # 默认无约束
            cfg['Stick'] = []
            print(f"警告: 未为分子类型 {mol_type} 定义运动学约束")

        # 识别孤立原子
        cur_selected = []
        for stick in cfg.get('Stick', []):
            cur_selected.extend(stick)

        isolated = [[i] for i in range(self.n_node) if i not in cur_selected]
        if isolated:
            cfg['Isolated'] = isolated

        return cfg

    def _get_normalized_adj(self, A):
        """获取归一化邻接矩阵"""
        A_ = torch.tensor(A, dtype=torch.float32)
        D = torch.sum(A_, axis=1)
        D[D <= 10e-5] = 10e-5  # 防止除零
        diag = torch.reciprocal(torch.sqrt(D))
        A_wave = torch.multiply(torch.multiply(diag.reshape((-1, 1)), A_),
                                diag.reshape((1, -1)))
        return A_wave

    def get_total_atoms(self):
        """返回分子中的总原子数（包含氢原子）"""
        return self.total_atoms

    def __getitem__(self, i):
        """
        根据索引获取数据样本

        Returns:
            根据for_hegnn参数返回不同的数据格式
        """
        if self.for_hegnn:
            # HEGNN格式：返回位置、速度、边属性等完整信息
            edge_attr = self.edge_attr

            # 为边添加约束类型标记
            stick_ind = torch.zeros_like(edge_attr)[..., -1].unsqueeze(-1)
            edges = self.edges

            # 标记刚性键和铰链约束
            for m in range(len(edges[0])):
                row, col = edges[0][m], edges[1][m]
                if 'Stick' in self.cfg:
                    for stick in self.cfg['Stick']:
                        if (row, col) in [(stick[0], stick[1]), (stick[1], stick[0])]:
                            stick_ind[m] = 1
                if 'Hinge' in self.cfg:
                    for hinge in self.cfg['Hinge']:
                        if (row, col) in [(hinge[0], hinge[1]), (hinge[1], hinge[0]),
                                          (hinge[0], hinge[2]), (hinge[2], hinge[0])]:
                            stick_ind[m] = 2

            edge_attr = torch.cat((edge_attr, stick_ind), dim=-1)
            cfg_tensor = {k: torch.from_numpy(np.array(v)) for k, v in self.cfg.items()}

            return (self.x_0[i], self.v_0[i], edge_attr,
                    self.mole_idx.unsqueeze(-1), self.x_t[i],
                    self.v_t[i], self.Z.unsqueeze(-1), cfg_tensor)
        else:
            # 传统格式：仅返回位置信息
            return (self.x_0[i], self.edge_attr,
                    self.mole_idx.unsqueeze(-1), self.x_t[i])

    def __len__(self):
        """返回数据集大小"""
        return len(self.x_0)

    def get_edges(self, batch_size, n_nodes):
        """获取边信息，支持批处理"""
        edges = [torch.LongTensor(self.edges[0]), torch.LongTensor(self.edges[1])]

        if batch_size == 1:
            return edges
        elif batch_size > 1:
            rows, cols = [], []
            for i in range(batch_size):
                # 修正：确保索引不超过总节点数
                rows.append(edges[0] + n_nodes * i)
                cols.append(edges[1] + n_nodes * i)
            edges = [torch.cat(rows), torch.cat(cols)]

        # 添加索引验证
        max_index = batch_size * n_nodes - 1
        if edges[0].max() > max_index or edges[1].max() > max_index:
            raise ValueError(
                f"边索引超出范围: 最大允许索引 {max_index}, 实际最大索引 {max(edges[0].max(), edges[1].max())}")

        return edges

    def get_cfg(self, batch_size, n_nodes, cfg):
        """获取运动学约束配置，支持批处理"""
        offset = torch.arange(batch_size) * n_nodes
        cfg_batch = {}

        for constraint_type in cfg:
            index = cfg[constraint_type]
            # 为批处理调整索引
            cfg_batch[constraint_type] = (index + offset.unsqueeze(-1).unsqueeze(-1).expand_as(index))
            cfg_batch[constraint_type] = cfg_batch[constraint_type].reshape(-1, index.shape[-1])

            if constraint_type == 'Isolated':
                cfg_batch[constraint_type] = cfg_batch[constraint_type].squeeze(-1)

        return cfg_batch


def get_normalized_adj(A):
    """
    工具函数：返回度归一化的邻接矩阵
    """
    A_ = torch.tensor(A, dtype=torch.float32)
    D = torch.sum(A_, axis=1)
    D[D <= 10e-5] = 10e-5
    diag = torch.reciprocal(torch.sqrt(D))
    A_wave = torch.multiply(torch.multiply(diag.reshape((-1, 1)), A_),
                            diag.reshape((1, -1)))
    return A_wave


# 测试代码
if __name__ == "__main__":
    # 测试数据集功能
    print("测试MD17Dataset类...")

    # 测试传统格式
    print("\n1. 测试传统格式 (for_hegnn=False):")
    dataset = MD17Dataset(partition='train', max_samples=10, delta_frame=10,
                          num_past=5, data_dir='md17', molecule_type='benzene',
                          for_hegnn=False)
    print(f"数据集大小: {len(dataset)}")
    sample = dataset[0]
    print(f"样本格式: {len(sample)} 个元素")
    print(f"位置序列形状: {sample[0].shape}")

    # 测试HEGNN格式
    print("\n2. 测试HEGNN格式 (for_hegnn=True):")
    dataset_hegnn = MD17Dataset(partition='train', max_samples=10, delta_frame=10,
                                num_past=1, data_dir='md17', molecule_type='benzene',
                                for_hegnn=True)
    print(f"HEGNN数据集大小: {len(dataset_hegnn)}")
    sample_hegnn = dataset_hegnn[0]
    print(f"HEGNN样本格式: {len(sample_hegnn)} 个元素")
    print(f"位置形状: {sample_hegnn[0].shape}")
    print(f"速度形状: {sample_hegnn[1].shape}")

    print("\n数据集测试完成!")