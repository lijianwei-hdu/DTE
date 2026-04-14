import numpy as np
import torch
import pickle as pkl
import os
import networkx as nx
from networkx.algorithms import tree

class PhysicochemicalNormalizer:
    """基于物理化学原理的原子特征归一化器"""

    def __init__(self):
        self.scalers = {}
        self.fitted = False
        self.property_stats = {}

    def fit(self, atomic_properties_dict):
        """拟合归一化器"""
        # 收集所有属性值
        all_properties = []
        for props in atomic_properties_dict.values():
            all_properties.append(props)

        all_properties = np.array(all_properties)

        # 为每个属性计算物理化学相关的统计量
        self.property_stats = {}
        for i in range(all_properties.shape[1]):
            prop_values = all_properties[:, i]

            # 基于属性类型选择不同的归一化策略
            if i == 0:  # 电负性 - 使用对数归一化
                self.property_stats[i] = {
                    'type': 'log',
                    'min': np.min(prop_values),
                    'max': np.max(prop_values),
                    'mean': np.mean(prop_values)
                }
            elif i == 1:  # 原子半径 - 使用平方根归一化
                self.property_stats[i] = {
                    'type': 'sqrt',
                    'min': np.min(prop_values),
                    'max': np.max(prop_values)
                }
            elif i == 2:  # 价电子数 - 使用周期表感知归一化
                self.property_stats[i] = {
                    'type': 'periodic',
                    'max_valence': 8,  # 最大价电子数
                    'mean': np.mean(prop_values)
                }
            elif i == 3:  # 极化率 - 使用对数变换
                self.property_stats[i] = {
                    'type': 'log',
                    'min': np.min(prop_values),
                    'max': np.max(prop_values)
                }
            elif i == 4:  # 原子量 - 使用标准归一化
                self.property_stats[i] = {
                    'type': 'standard',
                    'mean': np.mean(prop_values),
                    'std': np.std(prop_values)
                }
            elif i == 5:  # 共价半径 - 使用平方根归一化
                self.property_stats[i] = {
                    'type': 'sqrt',
                    'min': np.min(prop_values),
                    'max': np.max(prop_values)
                }

        self.fitted = True

    def transform(self, atomic_num, properties):
        """转换原子特征"""
        if not self.fitted:
            raise ValueError("Normalizer must be fitted before transformation")

        normalized_props = []
        for i, prop in enumerate(properties):
            if i >= len(self.property_stats):
                # 对于未知属性，使用标准归一化
                normalized_props.append(prop / 10.0)
                continue

            stats = self.property_stats[i]
            if stats['type'] == 'log':
                # 对数归一化
                normalized = np.log(prop + 1) / np.log(stats['max'] + 1)
            elif stats['type'] == 'sqrt':
                # 平方根归一化
                normalized = np.sqrt(prop) / np.sqrt(stats['max'])
            elif stats['type'] == 'periodic':
                # 周期表感知归一化
                normalized = prop / stats['max_valence']
            elif stats['type'] == 'standard':
                # 标准归一化
                normalized = (prop - stats['mean']) / (stats['std'] + 1e-8)
                normalized = 1 / (1 + np.exp(-normalized))  # Sigmoid函数映射到[0,1]
            else:
                normalized = prop / 10.0  # 默认回退

            normalized_props.append(normalized)

        return normalized_props

    def _get_period(self, atomic_num):
        """获取原子在周期表中的周期"""
        if atomic_num <= 2:
            return 1
        elif atomic_num <= 10:
            return 2
        elif atomic_num <= 18:
            return 3
        elif atomic_num <= 36:
            return 4
        elif atomic_num <= 54:
            return 5
        elif atomic_num <= 86:
            return 6
        else:
            return 7

class MD22Dataset():
    """
    MD22 Dataset with Physicochemical Feature Normalization
    """

    def __init__(self, partition, max_samples, delta_frame, data_dir, molecule_type,
                 use_enhanced_features=False, normalization_method='physicochemical'):
        # 初始化参数
        self.use_enhanced_features = use_enhanced_features
        self.normalization_method = normalization_method

        if self.use_enhanced_features:
            self.normalizer = PhysicochemicalNormalizer()

        # setup a split, tentative setting
        train_par, val_par, test_par = 0.4, 0.3, 0.3
        full_dir = os.path.join(data_dir, molecule_type + '_dft.npz')
        split_dir = os.path.join(data_dir, molecule_type + '_split.pkl')
        data = np.load(full_dir)
        self.partition = partition
        self.molecule_type = molecule_type

        x = data['R']
        v = x[1:] - x[:-1]
        x = x[:-1]

        try:
            with open(split_dir, 'rb') as f:
                print('Got Split!')
                split = pkl.load(f)
        except:
            np.random.seed(100)

            _x = x[: -10]

            train_idx = np.random.choice(np.arange(_x.shape[0]), size=int(train_par * _x.shape[0]), replace=False)
            flag = np.zeros(_x.shape[0])
            for _ in train_idx:
                flag[_] = 1
            rest = [_ for _ in range(_x.shape[0]) if not flag[_]]
            val_idx = np.random.choice(rest, size=int(val_par * _x.shape[0]), replace=False)
            for _ in val_idx:
                flag[_] = 1
            rest = [_ for _ in range(_x.shape[0]) if not flag[_]]
            test_idx = np.random.choice(rest, size=int(test_par * _x.shape[0]), replace=False)

            # train_idx += 10000
            # val_idx += 10000
            # test_idx += 10000

            split = (train_idx, val_idx, test_idx)

            with open(split_dir, 'wb') as f:
                pkl.dump(split, f)
            print('Generate and save split!')

        if partition == 'train':
            st = split[0]
        elif partition == 'val':
            st = split[1]
        elif partition == 'test':
            st = split[2]
        else:
            raise NotImplementedError()

        st = st[:max_samples]

        z = data['z']
        print('mol idx:', z)
        # x = x[:, z > 1, ...]
        # v = v[:, z > 1, ...]
        # z = z[z > 1]

        x_0, v_0 = x[st], v[st]
        x_t, v_t = x[st + delta_frame], v[st + delta_frame]

        print('Got {:d} samples!'.format(x_0.shape[0]))

        mole_idx = z
        n_node = mole_idx.shape[0]
        self.n_node = n_node

        # 创建原子属性字典并拟合归一化器
        if self.use_enhanced_features:
            self.atomic_properties = self._create_atomic_properties_dict()
            self.normalizer.fit(self.atomic_properties)
            self.enhanced_features = self._create_enhanced_atomic_features(mole_idx)
        else:
            self.atomic_properties = None
            self.enhanced_features = None

        _lambda = 2.5

        def d(_i, _j, _t):
            return np.sqrt(np.sum((x[_t][_i] - x[_t][_j]) ** 2))

        n = z.shape[0]

        self.Z = torch.Tensor(z)

        atom_edges = torch.zeros(n, n).int()
        for i in range(n):
            for j in range(n):
                if i != j:
                    _d = d(i, j, 0)
                    if _d < _lambda:
                        atom_edges[i][j] = 1

        atom_edges2 = atom_edges @ atom_edges
        self.atom_edge = atom_edges
        self.atom_edge2 = atom_edges2
        edge_attr = []
        # Initialize edges and edge_attributes
        rows, cols = [], []
        for i in range(n_node):
            for j in range(n_node):
                if i != j:
                    if self.atom_edge[i][j]:
                        rows.append(i)
                        cols.append(j)
                        edge_attr.append([mole_idx[i], mole_idx[j], 1])
                    #     assert not self.atom_edge2[i][j]
                    # if self.atom_edge2[i][j]:
                    #     rows.append(i)
                    #     cols.append(j)
                    #     edge_attr.append([mole_idx[i], mole_idx[j], 2])
                    #     assert not self.atom_edge[i][j]

        edges = [rows, cols]  # edges for equivariant message passing
        edge_attr = torch.Tensor(np.array(edge_attr))  # [edge, 3]
        self.edge_attr = edge_attr  # [edge, 3]
        self.edges = edges  # [2, edge]

        all_edges = {}

        for i in range(n):
            for j in range(i + 1, n):
                _d = d(i, j, 0)
                if _d < _lambda:
                    idx_i, idx_j = z[i], z[j]
                    if idx_i < idx_j:
                        idx_i, idx_j = idx_j, idx_i
                    if (idx_i, idx_j) in all_edges:
                        all_edges[(idx_i, idx_j)].append([i, j])
                    else:
                        all_edges[(idx_i, idx_j)] = [[i, j]]

        print(all_edges)
        # select the type of bonds to preserve the bond constraint
        # conf_edges = []
        # for key in all_edges:
        #     # if True:
        #     assert abs(key[0] - key[1]) <= 2
        #     conf_edges.extend(all_edges[key])

        # print(conf_edges)
        # self.conf_edges = conf_edges
        self.x_0, self.v_0, self.x_t, self.v_t = torch.Tensor(x_0), torch.Tensor(v_0), torch.Tensor(x_t), torch.Tensor(
            v_t)
        self.mole_idx = torch.Tensor(mole_idx)

        self.cfg = self.sample_cfg()

    def _create_atomic_properties_dict(self):
        """创建扩展的原子物理化学属性字典"""
        atomic_properties = {
            1: [2.20, 53.0, 1, 0.666, 1.008, 0.37],  # 氢(H): 电负性, 半径, 价电子, 极化率, 原子量, 共价半径
            6: [2.55, 67.0, 4, 1.76, 12.01, 0.77],  # 碳(C)
            7: [3.04, 56.0, 5, 1.10, 14.01, 0.75],  # 氮(N)
            8: [3.44, 48.0, 6, 0.802, 16.00, 0.73],  # 氧(O)
            9: [3.98, 42.0, 7, 0.557, 19.00, 0.71],  # 氟(F)
            15: [2.19, 98.0, 5, 3.63, 30.97, 1.06],  # 磷(P)
            16: [2.58, 88.0, 6, 2.90, 32.06, 1.02],  # 硫(S)
            17: [3.16, 79.0, 7, 2.18, 35.45, 0.99],  # 氯(Cl)
            35: [2.96, 94.0, 7, 3.05, 79.90, 1.14],  # 溴(Br)
            53: [2.66, 115.0, 7, 5.35, 126.90, 1.33],  # 碘(I)
        }
        return atomic_properties

    def _create_enhanced_atomic_features(self, mole_idx):
        """创建使用物理化学归一化的增强原子特征"""
        enhanced_features = []

        for atomic_num in mole_idx:
            atomic_num_int = int(atomic_num)
            if atomic_num_int in self.atomic_properties:
                properties = self.atomic_properties[atomic_num_int]

                # 使用物理化学归一化方法
                normalized_properties = self.normalizer.transform(atomic_num_int, properties)

                # 添加原子序数（也进行归一化）
                normalized_atomic_num = atomic_num_int / 54.0  # 假设最大原子序数为54

                # 组合特征
                feature_vector = [normalized_atomic_num] + normalized_properties

            else:
                # 对于未知元素，使用简单归一化
                feature_vector = [atomic_num_int / 54.0] + [0.0] * len(self.atomic_properties[1])

            enhanced_features.append(feature_vector)

        return torch.Tensor(enhanced_features)

    def get_node_feat_dim(self):
        """获取节点特征维度"""
        if self.use_enhanced_features:
            return self.enhanced_features.shape[-1]  # 增强特征的维度
        else:
            return 1  # 原始原子电荷的维度

    def sample_cfg(self):
        """
        Kinematics Decomposition
        """
        cfg = {}
        # if self.molecule_type == 'benzene_old':
        #     cfg['Stick'] = [(0, 1), (2, 3), (4, 5)]
        # elif self.molecule_type == 'aspirin':
        #     cfg['Stick'] = [(0, 2), (1, 3), (5, 6), (7, 10), (11, 12)]
        # elif self.molecule_type == 'ethanol':
        #     cfg['Stick'] = [(0, 1)]
        # elif self.molecule_type == 'malonaldehyde':
        #     cfg['Stick'] = [(1, 2)]
        # elif self.molecule_type == 'naphthalene':
        #     cfg['Stick'] = [(0, 1), (2, 3), (4, 9), (5, 6), (7, 8)]
        # elif self.molecule_type == 'salicylic':
        #     cfg['Stick'] = [(0, 9), (1, 2), (4, 5), (6, 7)]
        # elif self.molecule_type == 'toluene':
        #     cfg['Stick'] = [(2, 3), (5, 6), (0, 1)]
        # elif self.molecule_type == 'uracil':
        #     cfg['Stick'] = [(0, 1), (3, 4)]
        # else:
        #     raise NotImplementedError()
        # cfg['Stick'] = self.bond_index
        cur_selected = []
        # for _ in cfg['Stick']:
        #     cur_selected.append(_[0])
        #     cur_selected.append(_[1])
        cfg['Isolated'] = [[_] for _ in range(self.n_node) if _ not in cur_selected]
        if len(cfg['Isolated']) == 0:
            cfg.pop('Isolated')

        return cfg

    def __getitem__(self, i):

        cfg = self.cfg

        edge_attr = self.edge_attr
        stick_ind = torch.zeros_like(edge_attr)[..., -1].unsqueeze(-1)
        edges = self.edges

        for m in range(len(edges[0])):
            row, col = edges[0][m], edges[1][m]
            if 'Stick' in cfg:
                for stick in cfg['Stick']:
                    if (row, col) in [(stick[0], stick[1]), (stick[1], stick[0])]:
                        stick_ind[m] = 1
            if 'Hinge' in cfg:
                for hinge in cfg['Hinge']:
                    if (row, col) in [(hinge[0], hinge[1]), (hinge[1], hinge[0]), (hinge[0], hinge[2]), (hinge[2], hinge[0])]:
                        stick_ind[m] = 2
        edge_attr = torch.cat((edge_attr, stick_ind), dim=-1)  # [edge, 2]
        cfg = {_: torch.from_numpy(np.array(cfg[_])) for _ in cfg}

        # 根据是否使用增强特征返回不同的charges
        if self.use_enhanced_features:
            charges = self.enhanced_features
        else:
            charges = self.mole_idx.unsqueeze(-1)

        return self.x_0[i], self.v_0[i], edge_attr, charges, self.x_t[i], self.v_t[i], self.Z.unsqueeze(-1), cfg

    def __len__(self):
        return len(self.x_0)

    def get_edges(self, batch_size, n_nodes):
        edges = [torch.LongTensor(self.edges[0]), torch.LongTensor(self.edges[1])]
        if batch_size == 1:
            return edges
        elif batch_size > 1:
            rows, cols = [], []
            for i in range(batch_size):
                rows.append(edges[0] + n_nodes * i)
                cols.append(edges[1] + n_nodes * i)
            edges = [torch.cat(rows), torch.cat(cols)]
        return edges

    @staticmethod
    def get_cfg(batch_size, n_nodes, cfg):
        offset = torch.arange(batch_size) * n_nodes
        for type in cfg:
            index = cfg[type]  # [B, n_type, node_per_type]
            cfg[type] = (index + offset.unsqueeze(-1).unsqueeze(-1).expand_as(index)).reshape(-1, index.shape[-1])
            if type == 'Isolated':
                cfg[type] = cfg[type].squeeze(-1)
        return cfg