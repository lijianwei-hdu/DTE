import numpy as np
import torch
import pickle as pkl
import os
import networkx as nx
from networkx.algorithms import tree
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from scipy import stats
import torch.nn.functional as F


class AdvancedAtomicNormalizer:
    """先进的原子特征归一化器"""

    def __init__(self, normalization_method='physicochemical'):
        self.normalization_method = normalization_method
        self.scalers = {}
        self.fitted = False

    def fit(self, atomic_properties_dict):
        """拟合归一化器"""
        if self.normalization_method == 'physicochemical':
            self._fit_physicochemical(atomic_properties_dict)
        elif self.normalization_method == 'quantile':
            self._fit_quantile(atomic_properties_dict)
        elif self.normalization_method == 'periodic':
            self._fit_periodic(atomic_properties_dict)
        elif self.normalization_method == 'adaptive':
            self._fit_adaptive(atomic_properties_dict)

        self.fitted = True

    def transform(self, atomic_num, properties):
        """转换原子特征"""
        if not self.fitted:
            raise ValueError("Normalizer must be fitted before transformation")

        if self.normalization_method == 'physicochemical':
            return self._transform_physicochemical(atomic_num, properties)
        elif self.normalization_method == 'quantile':
            return self._transform_quantile(atomic_num, properties)
        elif self.normalization_method == 'periodic':
            return self._transform_periodic(atomic_num, properties)
        elif self.normalization_method == 'adaptive':
            return self._transform_adaptive(atomic_num, properties)

    def _fit_physicochemical(self, atomic_properties_dict):
        """基于物理化学原理的归一化"""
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
            elif i == 3:  # 极化率 - 使用Box-Cox变换
                # 确保所有值为正
                positive_vals = prop_values + 0.1
                self.property_stats[i] = {
                    'type': 'boxcox',
                    'fitted_lambda': stats.boxcox_normmax(positive_vals),
                    'min': np.min(positive_vals),
                    'max': np.max(positive_vals)
                }

    def _transform_physicochemical(self, atomic_num, properties):
        """应用物理化学归一化"""
        normalized_props = []
        for i, prop in enumerate(properties):
            if i >= len(self.property_stats):
                # 对于未知属性，使用标准归一化
                normalized_props.append(prop / 10.0)  # 简单缩放
                continue

            stats = self.property_stats[i]
            if stats['type'] == 'log':
                # 对数归一化：log(x + 1) / log(max + 1)
                normalized = np.log(prop + 1) / np.log(stats['max'] + 1)
            elif stats['type'] == 'sqrt':
                # 平方根归一化：sqrt(x) / sqrt(max)
                normalized = np.sqrt(prop) / np.sqrt(stats['max'])
            elif stats['type'] == 'periodic':
                # 周期表感知归一化：考虑电子层填充
                normalized = prop / stats['max_valence']
                # 添加周期性波动
                period = self._get_period(atomic_num)
                normalized *= (1 + 0.1 * np.sin(2 * np.pi * period / 7))
            elif stats['type'] == 'boxcox':
                # Box-Cox变换
                positive_val = prop + 0.1
                if stats['fitted_lambda'] == 0:
                    transformed = np.log(positive_val)
                else:
                    transformed = (positive_val ** stats['fitted_lambda'] - 1) / stats['fitted_lambda']
                # 最小-最大归一化
                normalized = (transformed - stats['min']) / (stats['max'] - stats['min'])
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

    def _fit_quantile(self, atomic_properties_dict):
        """分位数归一化"""
        all_properties = []
        atomic_nums = []
        for atomic_num, props in atomic_properties_dict.items():
            all_properties.append(props)
            atomic_nums.append(atomic_num)

        all_properties = np.array(all_properties)
        self.quantile_transformers = []

        for i in range(all_properties.shape[1]):
            prop_values = all_properties[:, i].reshape(-1, 1)
            qt = QuantileTransformer(n_quantiles=min(10, len(prop_values)),
                                     output_distribution='normal')
            qt.fit(prop_values)
            self.quantile_transformers.append(qt)

    def _transform_quantile(self, atomic_num, properties):
        """应用分位数归一化"""
        normalized_props = []
        for i, prop in enumerate(properties):
            if i < len(self.quantile_transformers):
                transformer = self.quantile_transformers[i]
                normalized = transformer.transform([[prop]])[0][0]
                # 将正态分布结果映射到[0,1]
                normalized = (normalized + 3) / 6  # 假设正态分布，映射到[0,1]
                normalized = np.clip(normalized, 0, 1)
            else:
                normalized = prop / 10.0
            normalized_props.append(normalized)
        return normalized_props

    def _fit_periodic(self, atomic_properties_dict):
        """周期表感知归一化"""
        self.periodic_stats = {}
        periods = {}

        # 按周期分组
        for atomic_num in atomic_properties_dict.keys():
            period = self._get_period(atomic_num)
            if period not in periods:
                periods[period] = []
            periods[period].append(atomic_num)

        # 为每个周期计算统计量
        for period, atoms in periods.items():
            prop_values = []
            for atomic_num in atoms:
                if atomic_num in atomic_properties_dict:
                    prop_values.append(atomic_properties_dict[atomic_num])

            if prop_values:
                prop_array = np.array(prop_values)
                self.periodic_stats[period] = {
                    'mean': np.mean(prop_array, axis=0),
                    'std': np.std(prop_array, axis=0),
                    'min': np.min(prop_array, axis=0),
                    'max': np.max(prop_array, axis=0)
                }

    def _transform_periodic(self, atomic_num, properties):
        """应用周期表感知归一化"""
        period = self._get_period(atomic_num)
        if period in self.periodic_stats:
            stats = self.periodic_stats[period]
            normalized_props = []
            for i, prop in enumerate(properties):
                if i < len(stats['mean']):
                    # 使用周期内的Z-score归一化
                    z_score = (prop - stats['mean'][i]) / (stats['std'][i] + 1e-8)
                    # 映射到[0,1]
                    normalized = 1 / (1 + np.exp(-z_score))  # Sigmoid函数
                else:
                    normalized = prop / 10.0
                normalized_props.append(normalized)
            return normalized_props
        else:
            return [p / 10.0 for p in properties]

    def _fit_adaptive(self, atomic_properties_dict):
        """自适应多方法归一化"""
        # 同时拟合多种方法
        self.physicochemical_normalizer = AdvancedAtomicNormalizer('physicochemical')
        self.quantile_normalizer = AdvancedAtomicNormalizer('quantile')
        self.periodic_normalizer = AdvancedAtomicNormalizer('periodic')

        self.physicochemical_normalizer.fit(atomic_properties_dict)
        self.quantile_normalizer.fit(atomic_properties_dict)
        self.periodic_normalizer.fit(atomic_properties_dict)

    def _transform_adaptive(self, atomic_num, properties):
        """应用自适应归一化"""
        # 使用多种方法并加权平均
        norm1 = self.physicochemical_normalizer.transform(atomic_num, properties)
        norm2 = self.quantile_normalizer.transform(atomic_num, properties)
        norm3 = self.periodic_normalizer.transform(atomic_num, properties)

        # 基于属性类型自适应权重
        weights = []
        for i, prop in enumerate(properties):
            if i == 0:  # 电负性：偏向物理化学方法
                weights.append([0.5, 0.3, 0.2])
            elif i == 1:  # 原子半径：偏向分位数方法
                weights.append([0.3, 0.5, 0.2])
            elif i == 2:  # 价电子数：偏向周期表方法
                weights.append([0.2, 0.3, 0.5])
            else:  # 其他属性：均衡权重
                weights.append([0.33, 0.33, 0.34])

        # 计算加权平均
        normalized_props = []
        for i in range(len(properties)):
            weighted_avg = (weights[i][0] * norm1[i] +
                            weights[i][1] * norm2[i] +
                            weights[i][2] * norm3[i])
            normalized_props.append(weighted_avg)

        return normalized_props


class MD17Dataset2():
    """
    MD17 Dataset with Advanced Atomic Feature Normalization
    """

    def __init__(self, partition, max_samples, delta_frame, num_past, data_dir, molecule_type,
                 use_enhanced_features=True, normalization_method='adaptive'):
        # 初始化参数
        self.normalization_method = normalization_method
        self.normalizer = AdvancedAtomicNormalizer(normalization_method)

        # [原有代码保持不变，直到原子属性字典创建]
        train_par, val_par, test_par = 0.1, 0.05, 0.05
        full_dir = os.path.join(data_dir, molecule_type + '_dft.npz')
        split_dir = os.path.join(data_dir, molecule_type + '_split.pkl')
        data = np.load(full_dir)
        self.partition = partition
        self.molecule_type = molecule_type
        self.use_enhanced_features = use_enhanced_features

        ### (all_frame, n_node, 3)
        x = data['R']

        ### zero centered to avoid numerical instability
        if molecule_type == 'benzene':
            x_mean = x.mean(axis=-2, keepdims=True)
            x = x - x_mean

        x = x[:-1]

        # [数据加载和分割代码保持不变]
        try:
            with open(split_dir, 'rb') as f:
                print('Got Split!')
                split = pkl.load(f)
        except:
            np.random.seed(100)

            _x = x[10000: -10000]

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

            train_idx += 10000
            val_idx += 10000
            test_idx += 10000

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
        self.original_z = data['z']
        self.total_atoms = self.original_z.shape[0]
        x = x[:, z > 1, ...]
        z = z[z > 1]

        self.x = x

        print(f"数据数量: {len(self.x)}")
        x_0 = np.stack([x[[k + i * delta_frame for i in range(num_past)]] for k in st])
        x_t = x[st + delta_frame * num_past]

        print('Got {:d} samples!'.format(x_0.shape[0]))

        mole_idx = z
        n_node = mole_idx.shape[0]
        self.n_node = n_node

        # 创建原子属性字典
        self.atomic_properties = self._create_atomic_properties_dict()

        # 拟合归一化器
        self.normalizer.fit(self.atomic_properties)

        # 生成增强的原子特征
        if self.use_enhanced_features:
            self.enhanced_features = self._create_enhanced_atomic_features(mole_idx)
        else:
            self.enhanced_features = torch.Tensor(mole_idx).unsqueeze(-1)

        # [后续的图构建代码保持不变]
        _lambda = 1.6

        def d(_i, _j, _t):
            return np.sqrt(np.sum((x[_t][_i] - x[_t][_j]) ** 2))

        n = z.shape[0]

        self.Z = torch.Tensor(z)

        atom_edges = torch.ones(n, n).int()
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
        rows, cols = [], []
        for i in range(n_node):
            for j in range(n_node):
                if i != j:
                    if self.atom_edge[i][j]:
                        rows.append(i)
                        cols.append(j)
                        edge_attr.append([mole_idx[i], mole_idx[j], 1.])
                        assert not self.atom_edge2[i][j]
                    if self.atom_edge2[i][j]:
                        rows.append(i)
                        cols.append(j)
                        edge_attr.append([mole_idx[i], mole_idx[j], 2.])
                        assert not self.atom_edge[i][j]

        edges = [rows, cols]
        edge_attr = torch.Tensor(np.array(edge_attr))
        self.edge_attr = edge_attr
        self.edges = edges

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
        conf_edges = []
        for key in all_edges:
            assert abs(key[0] - key[1]) <= 2
            conf_edges.extend(all_edges[key])

        print(conf_edges)
        self.conf_edges = conf_edges
        self.x_0, self.x_t = torch.Tensor(x_0), torch.Tensor(x_t)

        self.mole_idx = torch.Tensor(mole_idx)
        self.A = get_normalized_adj(self.atom_edge + self.atom_edge2)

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

    # atomic_properties = {
    #     1: [2.20, 53.0, 1, 0.666, 1.008, 0.37],  # 氢(H): 电负性, 半径, 价电子, 极化率, 原子量, 共价半径
    #     6: [2.55, 67.0, 4, 1.76, 12.01, 0.77],  # 碳(C)
    #     7: [3.04, 56.0, 5, 1.10, 14.01, 0.75],  # 氮(N)
    #     8: [3.44, 48.0, 6, 0.802, 16.00, 0.73],  # 氧(O)
    #     9: [3.98, 42.0, 7, 0.557, 19.00, 0.71],  # 氟(F)
    #     15: [2.19, 98.0, 5, 3.63, 30.97, 1.06],  # 磷(P)
    #     16: [2.58, 88.0, 6, 2.90, 32.06, 1.02],  # 硫(S)
    #     17: [3.16, 79.0, 7, 2.18, 35.45, 0.99],  # 氯(Cl)
    #     35: [2.96, 94.0, 7, 3.05, 79.90, 1.14],  # 溴(Br)
    #     53: [2.66, 115.0, 7, 5.35, 126.90, 1.33],  # 碘(I)
    # }

    def _create_enhanced_atomic_features(self, mole_idx):
        """创建使用先进归一化的增强原子特征"""
        enhanced_features = []

        for atomic_num in mole_idx:
            atomic_num_int = int(atomic_num)
            if atomic_num_int in self.atomic_properties:
                properties = self.atomic_properties[atomic_num_int]

                # 使用先进的归一化方法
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

    # [其余方法保持不变]
    def get_total_atoms(self):
        return self.total_atoms

    def __getitem__(self, i):
        if self.use_enhanced_features:
            return self.x_0[i], self.edge_attr, self.enhanced_features, self.x_t[i]
        else:
            return self.x_0[i], self.edge_attr, self.mole_idx.unsqueeze(-1), self.x_t[i]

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


def get_normalized_adj(A):
    A_ = torch.tensor(A, dtype=torch.float32)
    D = torch.sum(A_, axis=1)
    D[D <= 10e-5] = 10e-5
    diag = torch.reciprocal(torch.sqrt(D))
    A_wave = torch.multiply(torch.multiply(diag.reshape((-1, 1)), A_),
                            diag.reshape((1, -1)))
    return A_wave


# 测试代码
if __name__ == "__main__":
    # 测试不同的归一化方法
    normalization_methods = ['physicochemical', 'quantile', 'periodic', 'adaptive']

    for method in normalization_methods:
        print(f"\n=== 测试归一化方法: {method} ===")

        dataset = MD17Dataset(
            partition='train',
            max_samples=100,
            delta_frame=10,
            num_past=5,
            data_dir='./data',
            molecule_type='benzene',
            use_enhanced_features=True,
            normalization_method=method
        )

        sample = dataset[0]
        loc, edge_attr, charges, loc_end = sample
        print(f"特征维度: {charges.shape}")
        print(f"前5个原子的特征范围: ")
        for i in range(min(5, charges.shape[0])):
            atom_features = charges[i].detach().numpy()
            print(f"原子 {i}: 最小值={atom_features.min():.3f}, 最大值={atom_features.max():.3f}, "
                  f"均值={atom_features.mean():.3f}")