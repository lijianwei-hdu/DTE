import argparse
import torch
import torch.utils.data
from datasets.md17.dataset import MD17Dataset
# 条件导入MD17Dataset2
try:
    from md17.dataset2 import MD17Dataset2 as MD17Dataset2
except ImportError:
    MD17Dataset2 = None
    print("Warning: md17.dataset2 not found, will use original MD17Dataset for normestag10_18 model")
from models.model import *

import os
from torch import nn, optim
import json
import random
import numpy as np
import matplotlib.pyplot as plt
import logging  # 新增日志模块
import sys  # 新增系统模块
import time  # 新增时间模块


def setup_logging(exp_path, start_time_str):
    """配置日志系统，同时输出到控制台和文件"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    # 创建日志文件夹的核心代码
    log_dir = f"{exp_path}/{args.model}_{start_time_str}"
    try:
        # 递归创建多级目录
        os.makedirs(log_dir, exist_ok=True)
        print(f"目录创建成功: {log_dir}")

    except Exception as e:
        print(f"创建失败: {str(e)}")

    # 创建带时间戳的日志文件名
    log_filename = f"{exp_path}/{args.model}_{start_time_str}/{args.model}.log"

    # 文件处理器
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # 修改后的格式化器 - 移除了时间戳
    formatter = logging.Formatter('%(levelname)s - %(message)s')

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger

parser = argparse.ArgumentParser(description='md17')
parser.add_argument('--batch_size', type=int, default=100,
                    help='input batch size for training')
parser.add_argument('--epochs', type=int, default=500,
                    help='number of epochs to train')
parser.add_argument('--no_cuda', action='store_true', default=False,
                    help='enables CUDA training')
parser.add_argument('--seed', type=int, default=2, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--test_interval', type=int, default=5, metavar='N',
                    help='how many epochs to wait before logging test')
parser.add_argument('--outf', type=str, default='logs_04_04/md17_logs', metavar='N',
                    help='folder to output the json log file')
parser.add_argument('--nf', type=int, default=16, metavar='N',
                    help='hidden dim')

parser.add_argument('--attention', type=int, default=0, metavar='N',
                    help='attention in the ae model')
parser.add_argument('--max_training_samples', type=int, default=500, metavar='N',
                    help='maximum amount of training samples')
parser.add_argument('--weight_decay', type=float, default=1e-12, metavar='N',
                    help='weight decay')
parser.add_argument('--data_dir', type=str, default='md17',
                    help='Data directory.')

parser.add_argument('--mol', type=str, default='aspirin',
                    help='Name of the molecule: aspirin, benzene, ethanol, malonaldehyde, naphthalene,salicylic, toluene, uracil')
parser.add_argument('--n_layers', type=int, default=2, metavar='N',
                    help='number of layers for the autoencoder')
parser.add_argument('--degree', type=int, default=2, metavar='N',
                    help='degree of the TFN and SE3')
parser.add_argument('--div', type=float, default=1, metavar='N',
                    help='timing experiment')
parser.add_argument('--exp_name', type=str, default='exp_10000', metavar='N', help='experiment_name')
parser.add_argument('--num_past', type=int, default=10,
                    help='Number of length of whole past time series.')
parser.add_argument('--time_point', type=int, default=5,
                    help='Time point of past time series (egnn):1,5,10.')
parser.add_argument('--delta_frame', type=int, default=10,
                    help='Number of frames delta.')
parser.add_argument('--model', type=str, default='normestag10_18', metavar='N',
                    help='available models: baseline, egnn, aglstan,se3_transformer,eqmotion,tfn,estag,normestag,normestag10_18')
parser.add_argument('--lr', type=float, default=5e-3, metavar='N',
                    help='learning rate')
parser.add_argument('--fft', type=eval, default=True,
                    help='Use FFT ')
parser.add_argument('--eat', type=eval, default=True,
                    help='Use EAT')
parser.add_argument('--with_mask', action='store_true', default=False,
                    help='mask the future frame if use eat')
parser.add_argument('--tempo', type=eval, default=True, help='Use temporal pooling')
parser.add_argument('--save_m', type=eval, default=True, help='whether to save model')
parser.add_argument('--sp_filter', type=eval, default=True, help='whether to use spectral filter on frequency')
parser.add_argument('--snorm_bool', type=eval, default=True,
                    help='Use snorm_bool ')
parser.add_argument('--tnorm_bool', type=eval, default=True,
                    help='Use tnorm_bool ')
parser.add_argument('--layer1', type=int, default=1,
                    help='layer for SNorm and TNorm ')
parser.add_argument('--layer2', type=int, default=1,
                    help='layer for Encoder ')
parser.add_argument('--layer3', type=int, default=1,
                    help='layer for Encoder2 ')

args = parser.parse_args()
###########################
# args.vel = False

args.cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if args.cuda else "cpu")
loss_mse = nn.MSELoss()

# 获取当前时间字符串
start_time_str = time.strftime("%Y%m%d_%H%M%S")

# 创建实验目录
try:
    os.makedirs(args.outf)
except OSError:
    pass

exp_path = os.path.join(args.outf, f"exp_{args.mol}", args.model)
try:
    os.makedirs(exp_path, exist_ok=True)
except OSError:
    pass

# 配置日志系统
logger = setup_logging(exp_path, start_time_str)
logger.info("Program started at: %s", start_time_str)
logger.info("Arguments: %s", args)


def main():
    # 设置随机种子
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    logger.info("Set random seed: %d", seed)

    # 根据模型选择数据集类
    if args.model == 'normestag10_18':
        if MD17Dataset2 is not None:
            DatasetClass = MD17Dataset2
            logger.info("Using MD17Dataset2 for normestag10_18 model")
        else:
            DatasetClass = MD17Dataset
            logger.warning("MD17Dataset2 not available, falling back to MD17Dataset for normestag10_18 model")
    else:
        DatasetClass = MD17Dataset
        logger.info("Using standard MD17Dataset for %s model", args.model)

    normalization_method ='adaptive'
    # ['physicochemical', 'quantile', 'periodic', 'adaptive']
    logger.info("Loading datasets...")
    dataset_train = DatasetClass(partition='train', max_samples=args.max_training_samples, data_dir=args.data_dir,
                                molecule_type=args.mol,delta_frame=args.delta_frame, num_past=args.num_past)
    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                               num_workers=0)

    dataset_val = DatasetClass(partition='val', max_samples=2000, data_dir=args.data_dir,
                              molecule_type=args.mol, delta_frame=args.delta_frame, num_past=args.num_past)
    loader_val = torch.utils.data.DataLoader(dataset_val, batch_size=args.batch_size, shuffle=True, drop_last=False,
                                             num_workers=0)

    dataset_test = DatasetClass(partition='test', max_samples=2000, data_dir=args.data_dir,
                               molecule_type=args.mol, delta_frame=args.delta_frame, num_past=args.num_past)
    loader_test = torch.utils.data.DataLoader(dataset_test, batch_size=args.batch_size, shuffle=True, drop_last=False,
                                              num_workers=0)
    # 获取原子总数（含氢原子）
    total_atoms = dataset_train.get_total_atoms()
    in_edge_nf = dataset_train.edge_attr.shape[-1]
    nodes_att_dim = 0
    if args.fft and args.model == 'estag':
        in_edge_nf = args.num_past - 1
        nodes_att_dim = args.num_past - 1
    if args.fft and args.model == 'normestag10_18':
        in_edge_nf = args.num_past - 1
        nodes_att_dim = args.num_past - 1

    n_nodes = dataset_train.x_t.shape[1]
    logger.info("in_edge_nf: %d", in_edge_nf)

    # 初始化模型

    if args.model == 'estag':
        model = ESTAG(num_past=args.num_past, num_future=1, in_node_nf=1, in_edge_nf=in_edge_nf, hidden_nf=args.nf,
                      fft=args.fft, eat=args.eat, nodes_att_dim=nodes_att_dim,
                      device=device, n_layers=args.n_layers, n_nodes=n_nodes, with_mask=args.with_mask,
                      tempo=args.tempo)
    elif args.model == 'normestag10_18':
        model = normESTAG10_18(num_past=args.num_past, num_future=1, in_node_nf=7, in_edge_nf=in_edge_nf, hidden_nf=args.nf,
                          fft=args.fft, eat=args.eat, nodes_att_dim=nodes_att_dim,
                          device=device, n_layers=args.n_layers, n_nodes=n_nodes, total_atoms=total_atoms,
                          batch_size=args.batch_size,
                          with_mask=args.with_mask, tempo=args.tempo, snorm_bool=args.snorm_bool,
                          tnorm_bool=args.tnorm_bool, layer1=args.layer1, layer2=args.layer2, layer3=args.layer3)

    else:
        logger.error("Wrong model specified: %s", args.model)
        raise Exception("Wrong model specified")

    logger.info("Model architecture:\n%s", str(model))

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    results = {'epochs': [], 'test loss': [], 'val loss': [], 'train loss': []}
    best_val_loss = 1e8
    best_test_loss = 1e8
    best_epoch = 0
    best_train_loss = 1e8

    start_time = time.time()
    logger.info("Starting training for %d epochs...", args.epochs)

    for epoch in range(args.epochs):
        train_loss = train(model, optimizer, epoch, loader_train)
        results['train loss'].append(train_loss)
        if epoch % args.test_interval == 0:
            val_loss = train(model, optimizer, epoch, loader_val, backprop=False)
            test_loss = train(model, optimizer, epoch, loader_test, backprop=False)
            results['epochs'].append(epoch)
            results['val loss'].append(val_loss)
            results['test loss'].append(test_loss)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_test_loss = test_loss
                best_train_loss = train_loss
                best_epoch = epoch

                if args.save_m:
                    model_path = f'{exp_path}/saved_model.pth'
                    torch.save(model, model_path)
                    # logger.info("Saved model to: %s", model_path)

            logger.info("*** Best Val Loss: %.5f \t Best Test Loss: %.5f \t Best Epoch: %d",
                        best_val_loss, best_test_loss, best_epoch)

        json_object = json.dumps(results, indent=4)
        with open(f"{exp_path}/{args.model}_{start_time_str}/{args.model}_loss.json", "w") as outfile:
            outfile.write(json_object)

    end_time = time.time()
    training_time = (end_time - start_time) / args.epochs
    logger.info("Training completed. Avg epoch time: %.2f seconds", training_time)

    # 打印最佳结果
    logger.info("Best results:")
    logger.info("best_train = %.8f", best_train_loss)
    logger.info("best_val = %.8f", best_val_loss)
    logger.info("best_test = %.8f", best_test_loss)
    logger.info("best_epoch = %d", best_epoch)


    return best_train_loss, best_val_loss, best_test_loss, best_epoch


def train(model, optimizer, epoch, loader, backprop=True):
    if backprop:
        model.train()
    else:
        model.eval()

    res = {'epoch': epoch, 'loss': 0, 'counter': 0}

    # 多特征代码
    use_enhanced_features = True
    for batch_idx, data in enumerate(loader):
        if use_enhanced_features:
            # 增强特征处理：特征维度可能不同
            batch_size, _, n_nodes, _ = data[0].size()
            data = [d.to(device) for d in data]

            # 对不同类型的张量进行不同的reshape处理
            processed_data = []
            for i, d in enumerate(data):
                if len(d.shape) == 3:  # 节点特征（增强后的特征维度）
                    # 增强特征形状: (batch_size, n_nodes, feature_dim)
                    processed_data.append(d.view(-1, d.size(2)))
                else:  # 坐标数据
                    # 坐标形状: (batch_size, num_past, n_nodes, 3)
                    processed_data.append(d.permute(1, 0, 2, 3).reshape(d.size(1), -1, d.size(3)))

            loc, edge_attr, charges, loc_end = processed_data
        else:
            # 原始特征处理（保持向后兼容）
            batch_size, _, n_nodes, _ = data[0].size()
            data = [d.to(device) for d in data]

            data = [
                d.view(-1, d.size(2)) if len(d.shape) == 3 else
                (d.permute(1, 0, 2, 3)).reshape(d.size(1), -1, d.size(3))
                for d in data
            ]

            loc, edge_attr, charges, loc_end = data

        edges = loader.dataset.get_edges(batch_size, n_nodes)
        edges = [edges[0].to(device), edges[1].to(device)]

        optimizer.zero_grad()


        if args.model == 'estag':
            loc_pred = model(charges, loc, edges, edge_attr)
        elif args.model == 'normestag10_18':
            loc_pred = model(charges, loc, edges, edge_attr)
        else:
            raise Exception("Wrong model")

        loss = loss_mse(loc_pred, loc_end)

        if backprop:
            loss.backward()
            optimizer.step()
        res['loss'] += loss.item() * batch_size
        res['counter'] += batch_size

    prefix = "" if backprop else "==> "
    log_msg = '%s epoch %d avg loss: %.5f' % (prefix + loader.dataset.partition, epoch, res['loss'] / res['counter'])

    if backprop:
        logger.info(log_msg)
    else:
        logger.info("VALIDATION: " + log_msg)

    return res['loss'] / res['counter']


if __name__ == "__main__":
    best_train_loss, best_val_loss, best_test_loss, best_epoch = main()
    
    
    