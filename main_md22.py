import argparse
import torch
import torch.utils.data
from datasets.md22.dataset2 import MD22Dataset
from models.egno import SEGNO, stSEGNO, EGNO
import os
from torch import nn, optim
import json
import random
import numpy as np
import logging
import sys
import time
import copy
import matplotlib.pyplot as plt

from models.model import ESTAG, normESTAG10_18

# 参数解析器
parser = argparse.ArgumentParser(description='Graph Mechanics Networks')
parser.add_argument('--exp_name', type=str, default='exp_1', metavar='N', help='experiment_name')
parser.add_argument('--batch_size', type=int, default=100, metavar='N',
                    help='input batch size for training (default: 128)')
parser.add_argument('--epochs', type=int, default=5000, metavar='N',
                    help='number of epochs to train (default: 10)')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='enables CUDA training')
parser.add_argument('--seed', type=int, default=5, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--log_interval', type=int, default=1, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--test_interval', type=int, default=5, metavar='N',
                    help='how many epochs to wait before logging test')
parser.add_argument('--outf', type=str, default='logs_11_17/md22_logs', metavar='N',
                    help='folder to output the json log file')
parser.add_argument('--lr', type=float, default=0.001, metavar='N',
                    help='learning rate')
parser.add_argument('--nf', type=int, default=64, metavar='N',
                    help='hidden dim')
parser.add_argument('--model', type=str, default='stsegno', metavar='N',
                    help='available models:  segno, stsegno, stsegno_no_st, stsegno_no_enhanced')
parser.add_argument('--attention', type=int, default=0, metavar='N',
                    help='attention in the ae model')
parser.add_argument('--n_layers', type=int, default=5, metavar='N',
                    help='number of layers for the autoencoder')
parser.add_argument('--max_training_samples', type=int, default=500, metavar='N',
                    help='maximum amount of training samples')
parser.add_argument('--weight_decay', type=float, default=1e-10, metavar='N',
                    help='weight decay')
parser.add_argument('--norm_diff', type=eval, default=False, metavar='N',
                    help='normalize_diff')
parser.add_argument('--tanh', type=eval, default=False, metavar='N',
                    help='use tanh')
parser.add_argument('--delta_frame', type=int, default=10,
                    help='Number of frames delta.')
parser.add_argument('--mol', type=str, default='nhme',
                    help='Name of the molecule:nhme  dha  atat  stachyose  atatcgcg  buckyball  nanotube')
parser.add_argument('--data_dir', type=str, default='md22',
                    help='Data directory.')
parser.add_argument('--learnable', type=eval, default=False, metavar='N',
                    help='Use learnable FK.')
parser.add_argument("--config_by_file", default=False, action="store_true", )
parser.add_argument('--save_m', type=eval, default=True, help='whether to save model')
parser.add_argument('--num_timesteps', type=int, default=1, help='Number of timesteps to predict')
parser.add_argument('--st', type=eval, default=True,
                    help='Use st')
# 新增参数：是否使用增强特征
parser.add_argument('--use_enhanced_features', type=eval, default=True,
                    help='Whether to use enhanced physicochemical features (only for stsegno model)')
parser.add_argument('--normalization_method', type=str, default='standard',
                    help='Normalization method for atomic features')

# 全局变量，用于跟踪是否已经初始化
_initialized = False
_logger = None


def setup_logging_once(exp_path, start_time_str, model_name, mol_name):
    """只执行一次的日志配置函数"""
    global _initialized, _logger

    if _initialized:
        return _logger

    # 创建日志文件夹
    log_dir = f"{exp_path}/{model_name}_{start_time_str}"
    try:
        os.makedirs(log_dir, exist_ok=True)
        print(f"目录创建成功: {log_dir}")
    except Exception as e:
        print(f"创建失败: {str(e)}")

    # 创建logger
    logger = logging.getLogger('SEGNO_Logger')
    logger.setLevel(logging.INFO)

    # 清除已有的处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # 文件处理器
    log_filename = f"{exp_path}/{model_name}_{start_time_str}/{model_name}.log"
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # 格式化器
    formatter = logging.Formatter('%(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    _initialized = True
    _logger = logger
    return logger


def main():
    # 解析参数
    args = parser.parse_args()
    if args.config_by_file:
        job_param_path = 'configs/simple_config_md17.json'
        with open(job_param_path, 'r') as f:
            hyper_params = json.load(f)
            args.exp_name = hyper_params["exp_name"]
            args.batch_size = hyper_params["batch_size"]
            args.epochs = hyper_params["epochs"]
            args.no_cuda = hyper_params["no_cuda"]
            args.seed = hyper_params["seed"]
            args.lr = hyper_params["lr"]
            args.nf = hyper_params["nf"]
            args.model = hyper_params["model"]
            args.attention = hyper_params["attention"]
            args.n_layers = hyper_params["n_layers"]
            args.max_training_samples = hyper_params["max_training_samples"]
            args.data_dir = hyper_params["data_dir"]
            args.weight_decay = hyper_params["weight_decay"]
            args.norm_diff = hyper_params["norm_diff"]
            args.tanh = hyper_params["tanh"]
            args.learnable = hyper_params["learnable"]
            args.delta_frame = hyper_params["delta_frame"]
            args.mol = hyper_params["mol"]

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
    loss_mse = nn.MSELoss()

    # 消融实验模型配置
    if args.model == 'stsegno_no_st':
        # 消融实验1：禁用ST模块
        args.model = 'stsegno'
        args.st = False
        logger_prefix = "stsegno_no_st"
    elif args.model == 'stsegno_no_enhanced':
        # 消融实验2：禁用增强特征
        args.model = 'stsegno'
        args.use_enhanced_features = False
        logger_prefix = "stsegno_no_enhanced"
    else:
        logger_prefix = args.model

    # 使用与文档2相同的时间格式
    start_time_str = time.strftime("%Y%m%d_%H%M%S")

    # 创建实验目录结构 - 按照文档2的逻辑
    try:
        os.makedirs(args.outf, exist_ok=True)
    except OSError:
        pass

    # 按照文档2的目录结构: outf/exp_{mol}/{model}/
    exp_path = os.path.join(args.outf, f"exp_{args.mol}", logger_prefix)
    try:
        os.makedirs(exp_path, exist_ok=True)
    except OSError:
        pass

    # 配置日志系统（只执行一次）
    logger = setup_logging_once(exp_path, start_time_str, logger_prefix, args.mol)
    logger.info("Program started at: %s", start_time_str)
    logger.info("=== ABLATION STUDY CONFIGURATION ===")
    logger.info("Model type: %s", logger_prefix)
    logger.info("ST module enabled: %s", args.st)
    logger.info("Enhanced features enabled: %s", args.use_enhanced_features)
    logger.info("Normalization method: %s", args.normalization_method)
    logger.info("Arguments: %s", args)

    # 设置随机种子
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    logger.info("Set random seed: %d", seed)

    # 加载数据集 - 添加多特征支持
    logger.info("Loading datasets...")
    dataset_train = MD22Dataset(partition='train', max_samples=args.max_training_samples,
                                data_dir=args.data_dir, molecule_type=args.mol,
                                delta_frame=args.delta_frame,
                                use_enhanced_features=args.use_enhanced_features,
                                normalization_method=args.normalization_method)
    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=args.batch_size,
                                               shuffle=True, drop_last=True, num_workers=8)

    dataset_val = MD22Dataset(partition='val', max_samples=2000, data_dir=args.data_dir,
                              molecule_type=args.mol, delta_frame=args.delta_frame,
                              use_enhanced_features=args.use_enhanced_features,
                              normalization_method=args.normalization_method)
    loader_val = torch.utils.data.DataLoader(dataset_val, batch_size=args.batch_size,
                                             shuffle=False, drop_last=False, num_workers=8)

    dataset_test = MD22Dataset(partition='test', max_samples=2000, data_dir=args.data_dir,
                               molecule_type=args.mol, delta_frame=args.delta_frame,
                               use_enhanced_features=args.use_enhanced_features,
                               normalization_method=args.normalization_method)
    loader_test = torch.utils.data.DataLoader(dataset_test, batch_size=args.batch_size,
                                              shuffle=False, drop_last=False, num_workers=8)

    # 获取节点数量
    n_nodes = dataset_train.n_node
    logger.info("Number of nodes in molecule: %d", n_nodes)

    # 初始化模型 - 添加多特征支持
    logger.info("Initializing model: %s", logger_prefix)

    # 获取节点特征维度 - 根据模型类型分别处理
    if args.model == 'stsegno':
        # 只有stsegno模型会根据是否使用增强特征调整输入维度
        if args.use_enhanced_features:
            # 尝试获取增强特征的维度
            try:
                # 检查数据集是否有get_node_feat_dim方法
                if hasattr(dataset_train, 'get_node_feat_dim'):
                    in_node_nf = dataset_train.get_node_feat_dim()
                else:
                    # 从数据中推断特征维度
                    sample_data = next(iter(loader_train))
                    charges = sample_data[3]  # charges是第4个元素
                    in_node_nf = charges.shape[-1] if len(charges.shape) > 2 else 1
            except:
                in_node_nf = 5  # 默认增强特征维度
            logger.info("stsegno模型使用增强特征，维度: %d", in_node_nf)
        else:
            in_node_nf = 1  # 原始原子电荷的维度
            logger.info("stsegno模型使用原始原子电荷，维度: %d", in_node_nf)
    else:
        # segno和其他模型始终使用原始特征
        in_node_nf = 1  # 固定使用维度1
        logger.info("%s模型使用原始原子电荷，固定维度: %d", args.model, in_node_nf)
        # 获取节点特征维度 - 根据模型类型分别处理
    if args.model == 'normestag10_18':
        # 只有stsegno模型会根据是否使用增强特征调整输入维度
        if args.use_enhanced_features:
            # 尝试获取增强特征的维度
            try:
                # 检查数据集是否有get_node_feat_dim方法
                if hasattr(dataset_train, 'get_node_feat_dim'):
                    in_node_nf = dataset_train.get_node_feat_dim()
                else:
                    # 从数据中推断特征维度
                    sample_data = next(iter(loader_train))
                    charges = sample_data[3]  # charges是第4个元素
                    in_node_nf = charges.shape[-1] if len(charges.shape) > 2 else 1
            except:
                in_node_nf = 5  # 默认增强特征维度
            logger.info("stsegno模型使用增强特征，维度: %d", in_node_nf)
        else:
            in_node_nf = 1  # 原始原子电荷的维度
            logger.info("stsegno模型使用原始原子电荷，维度: %d", in_node_nf)
    # else:
    #     # segno和其他模型始终使用原始特征
    #     in_node_nf = 1  # 固定使用维度1
    #     logger.info("%s模型使用原始原子电荷，固定维度: %d", args.model, in_node_nf)

    # 根据模型类型初始化模型
    if args.model == 'segno':
        # segno模型始终使用固定输入维度
        model = SEGNO(in_node_nf=2, in_edge_nf=2 + 3, hidden_nf=args.nf, device=device, n_layers=args.n_layers,
                      recurrent=True, norm_diff=False, tanh=False)
    elif args.model == 'stsegno':
        # stsegno模型根据是否使用增强特征调整输入维度
        # 注意：stsegno的输入维度是 in_node_nf + 1（因为会拼接速度模量）
        model = stSEGNO(st=args.st, in_node_nf=in_node_nf + 1, in_edge_nf=2 + 3,
                        hidden_nf=args.nf, device=device, n_layers=args.n_layers,
                        recurrent=True, norm_diff=False, tanh=False, mol=args.mol)
    elif args.model == 'estag':
        model = ESTAG(num_past=1, num_future=1, in_node_nf=2, in_edge_nf=0, hidden_nf=args.nf,
                      fft=False, eat=True, nodes_att_dim=0,
                      device=device, n_layers=args.n_layers, n_nodes=n_nodes, with_mask=False,
                      tempo=True)
    elif args.model == 'normestag10_18':
        model = normESTAG10_18(num_past=1, num_future=1, in_node_nf=in_node_nf + 1, in_edge_nf=1,
                               hidden_nf=args.nf,
                               fft=False, eat=True, nodes_att_dim=0,
                               device=device, n_layers=args.n_layers, n_nodes=n_nodes, total_atoms=3,
                               batch_size=args.batch_size,
                               with_mask=False, tempo=True, snorm_bool=True,
                               tnorm_bool=True, layer1=1, layer2=1, layer3=1)
    elif args.model == 'egno':
        model = EGNO(in_node_nf=2, in_edge_nf=2 + 3, hidden_nf=args.nf, device=device, n_layers=args.n_layers,
                     with_v=True, flat=False, activation=nn.SiLU(),
                      num_modes=2)
    else:
        raise Exception("Wrong model specified")

    logger.info("Model architecture:\n%s", str(model))
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 扩展结果记录，包含训练、验证、测试损失
    results = {'epochs': [], 'loss': [], 'train_loss': [], 'val_loss': [], 'test_loss': []}
    best_val_loss = 1e8
    best_test_loss = 1e8
    best_epoch = 0
    best_train_loss = 1e8

    best_model_state = None
    best_optimizer_state = None

    start_time = time.time()
    logger.info("Starting training for %d epochs...", args.epochs)

    for epoch in range(args.epochs):
        train_loss = train(model, optimizer, epoch, loader_train, logger, device, loss_mse, args)
        results['train_loss'].append(train_loss)

        if epoch % args.test_interval == 0:
            val_loss = train(model, optimizer, epoch, loader_val, logger, device, loss_mse, args, backprop=False)
            test_loss = train(model, optimizer, epoch, loader_test, logger, device, loss_mse, args, backprop=False)

            results['epochs'].append(epoch)
            results['loss'].append(test_loss)
            results['val_loss'].append(val_loss)
            results['test_loss'].append(test_loss)

            # 保存最佳模型状态
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_test_loss = test_loss
                best_train_loss = train_loss
                best_epoch = epoch
                best_model_state = copy.deepcopy(model.state_dict())
                best_optimizer_state = copy.deepcopy(optimizer.state_dict())

                if args.save_m:
                    model_save_path = f"{exp_path}/saved_model.pth"
                    torch.save(model.state_dict(), model_save_path)
                    # logger.info("Saved best model to: %s", model_save_path)

            logger.info("*** Best Val Loss: %.5f \t Best Test Loss: %.5f \t Best Epoch %d"
                        % (best_val_loss, best_test_loss, best_epoch))

            # 早停逻辑
            if epoch - best_epoch > 100:
                logger.info("Early stopping at epoch %d", epoch)
                break

        # 保存结果到JSON文件
        json_object = json.dumps(results, indent=4)
        loss_file = f"{exp_path}/{logger_prefix}_{start_time_str}/{logger_prefix}_loss.json"
        with open(loss_file, "w") as outfile:
            outfile.write(json_object)

    end_time = time.time()
    training_time = (end_time - start_time) / args.epochs
    logger.info("Training completed. Avg epoch time: %.2f seconds", training_time)

    # 打印最佳结果
    logger.info("=== FINAL ABLATION STUDY RESULTS ===")
    logger.info("Model: %s", logger_prefix)
    logger.info("ST enabled: %s", args.st)
    logger.info("Enhanced features: %s", args.use_enhanced_features)
    logger.info("best_train = %.6f" % best_train_loss)
    logger.info("best_val = %.6f" % best_val_loss)
    logger.info("best_test = %.6f" % best_test_loss)
    logger.info("best_epoch = %d" % best_epoch)

    # 保存最佳结果到文本文件
    best_result_file = f"{exp_path}/{logger_prefix}_{start_time_str}/{logger_prefix}_best_results.txt"
    with open(best_result_file, "w") as f:
        f.write(f"model_type = {logger_prefix}\n")
        f.write(f"st_enabled = {args.st}\n")
        f.write(f"enhanced_features = {args.use_enhanced_features}\n")
        f.write(f"normalization_method = {args.normalization_method}\n")
        f.write(f"best_train = {best_train_loss}\n")
        f.write(f"best_val = {best_val_loss}\n")
        f.write(f"best_test = {best_test_loss}\n")
        f.write(f"best_epoch = {best_epoch}\n")


    return best_train_loss, best_val_loss, best_test_loss, best_epoch


def train(model, optimizer, epoch, loader, logger, device, loss_mse, args, backprop=True):
    if backprop:
        model.train()
    else:
        model.eval()

    res = {'epoch': epoch, 'loss': 0, 'coord_reg': 0, 'counter': 0, 'loss_stick': 0, 'loss_vel': 0, 'reg_loss': 0}

    total_batches = len(loader)

    for batch_idx, data in enumerate(loader):
        if batch_idx == total_batches - 1:
            continue

        batch_size, n_nodes, _ = data[0].size()
        data, cfg = data[:-1], data[-1]
        data = [d.to(device) for d in data]
        data = [d.view(-1, d.size(2)) for d in data]  # construct mini-batch graphs
        loc, vel, edge_attr, charges, loc_end, vel_end, Z = data

        edges = loader.dataset.get_edges(batch_size, n_nodes)
        edges = [edges[0].to(device), edges[1].to(device)]

        cfg = loader.dataset.get_cfg(batch_size, n_nodes, cfg)
        cfg = {_: cfg[_].to(device) for _ in cfg}

        if backprop:
            optimizer.zero_grad()

        # helper to compute reg loss
        reg_loss = 0

        if 'Stick' in cfg:
            stick = cfg['Stick']
            id0, id1 = stick[..., 0], stick[..., 1]
            stick_len_input = torch.sqrt(torch.sum((loc[id0] - loc[id1]) ** 2, dim=-1))
        if 'Hinge' in cfg:
            hinge = cfg['Hinge']
            id0, id1, id2 = hinge[..., 0], hinge[..., 1], hinge[..., 2]
            stick_len_input1 = torch.sqrt(torch.sum((loc[id0] - loc[id1]) ** 2, dim=-1))
            stick_len_input2 = torch.sqrt(torch.sum((loc[id0] - loc[id2]) ** 2, dim=-1))

        if args.model == 'gnn':
            nodes = torch.cat([loc, vel], dim=1)
            loc_pred = model(nodes, edges, edge_attr)
        elif args.model == 'estag':
            nodes = torch.sqrt(torch.sum(vel ** 2, dim=1)).unsqueeze(1).detach()
            nodes = torch.cat((nodes, Z / Z.max()), dim=-1)

            # 调整loc的维度：从 (batch_size * n_nodes, 3) 变为 (1, batch_size * n_nodes, 3)
            loc_expanded = loc.unsqueeze(0)

            loc_pred = model(nodes, loc_expanded, edges, edge_attr)
        elif args.model == 'normestag10_18':
                # stsegno模型根据是否使用增强特征构建节点特征
                nodes = torch.sqrt(torch.sum(vel ** 2, dim=1)).unsqueeze(1).detach()
                if args.use_enhanced_features:
                    # 使用增强特征：nodes = [速度模量] + [增强特征]
                    # 确保charges有正确的形状
                    if charges.dim() == 1:
                        charges = charges.unsqueeze(-1)
                    nodes = torch.cat((nodes, charges), dim=-1)
                else:
                    # 使用原始特征：nodes = [速度模量] + [原子电荷]
                    nodes = torch.cat((nodes, Z / Z.max()), dim=-1)
            # nodes = torch.sqrt(torch.sum(vel ** 2, dim=1)).unsqueeze(1).detach()
            # nodes = torch.cat((nodes, Z / Z.max()), dim=-1)

            # 调整loc的维度：从 (batch_size * n_nodes, 3) 变为 (1, batch_size * n_nodes, 3)
                loc_expanded = loc.unsqueeze(0)

                loc_pred = model(nodes, loc_expanded, edges, edge_attr)
        elif args.model == 'egno':
            nodes = torch.sqrt(torch.sum(vel ** 2, dim=1)).unsqueeze(1).detach()
            nodes = torch.cat((nodes, Z / Z.max()), dim=-1)
            rows, cols = edges
            loc_dist = torch.sum((loc[rows] - loc[cols]) ** 2, 1).unsqueeze(1)  # relative distances among locations
            edge_attr = torch.cat([edge_attr, loc_dist], 1).detach()  # concatenate all edge properties
            loc_mean = loc.view(batch_size, n_nodes, 3).mean(dim=1, keepdim=True).repeat(1, n_nodes, 1).view(-1,
                                                                                                             3)  # [BN, 3]
            loc_pred, vel_pred, _ = model(loc.detach(), nodes, edges, edge_attr, vel, loc_mean=loc_mean)
        elif args.model == 'egnn_vel' or args.model == 'segno' or args.model == 'stsegno':
            nodes = torch.sqrt(torch.sum(vel ** 2, dim=1)).unsqueeze(1).detach()

            # 根据模型类型和是否使用增强特征构建节点特征
            if args.model == 'segno' or args.model == 'egnn_vel':
                # segno和egnn_vel模型始终使用原始特征：nodes = [速度模量] + [原子电荷]
                nodes = torch.cat((nodes, Z / Z.max()), dim=-1)

            elif args.model == 'stsegno':
                # stsegno模型根据是否使用增强特征构建节点特征
                if args.use_enhanced_features:
                    # 使用增强特征：nodes = [速度模量] + [增强特征]
                    # 确保charges有正确的形状
                    if charges.dim() == 1:
                        charges = charges.unsqueeze(-1)
                    nodes = torch.cat((nodes, charges), dim=-1)
                else:
                    # 使用原始特征：nodes = [速度模量] + [原子电荷]
                    nodes = torch.cat((nodes, Z / Z.max()), dim=-1)

            rows, cols = edges
            loc_dist = torch.sum((loc[rows] - loc[cols]) ** 2, 1).unsqueeze(1)  # relative distances among locations
            edge_attr = torch.cat([edge_attr, loc_dist], 1).detach()  # concatenate all edge properties
            loc_pred = model(nodes, loc.detach(), edges, vel, edge_attr)
        else:
            raise Exception("Wrong model")

        # compute regularization loss
        if 'Stick' in cfg:
            stick = cfg['Stick']
            id0, id1 = stick[..., 0], stick[..., 1]
            stick_len_output = torch.sqrt(torch.sum((loc_pred[id0] - loc_pred[id1]) ** 2, dim=-1))
            reg_loss = reg_loss + torch.mean(torch.abs(stick_len_input - stick_len_output))
        if 'Hinge' in cfg:
            hinge = cfg['Hinge']
            id0, id1, id2 = hinge[..., 0], hinge[..., 1], hinge[..., 2]
            stick_len_output1 = torch.sqrt(torch.sum((loc_pred[id0] - loc_pred[id1]) ** 2, dim=-1))
            stick_len_output2 = torch.sqrt(torch.sum((loc_pred[id0] - loc_pred[id2]) ** 2, dim=-1))
            reg_loss = reg_loss + torch.mean(torch.abs(stick_len_input1 - stick_len_output1)) + torch.mean(
                torch.abs(stick_len_input2 - stick_len_output2))

        loss = loss_mse(loc_pred, loc_end)

        if backprop:
            if args.model == 'egnn_vel_cons':
                (loss + 0.1 * reg_loss).backward()
            else:
                loss.backward()
            optimizer.step()
        res['loss'] += loss.item() * batch_size
        try:
            res['reg_loss'] += reg_loss.item() * batch_size
        except:  # no reg loss (no sticks and hinges)
            pass
        res['counter'] += batch_size

    partition = loader.dataset.partition
    avg_loss = res['loss'] / res['counter']
    avg_reg_loss = res['reg_loss'] / res['counter'] if res['reg_loss'] > 0 else 0

    if backprop:
        logger.info(f"{partition} epoch {epoch} avg loss: {avg_loss:.5f} reg loss: {avg_reg_loss:.5f}")
    else:
        logger.info(f"VALIDATION: {partition} epoch {epoch} avg loss: {avg_loss:.5f} reg loss: {avg_reg_loss:.5f}")

    return avg_loss


if __name__ == "__main__":
    try:
        best_train_loss, best_val_loss, best_test_loss, best_epoch = main()
        if _logger:
            _logger.info("=== PROGRAM COMPLETED SUCCESSFULLY ===")
        print("best_train = %.6f" % best_train_loss)
        print("best_val = %.6f" % best_val_loss)
        print("best_test = %.6f" % best_test_loss)
        print("best_epoch = %d" % best_epoch)
    except Exception as e:
        if _logger:
            _logger.error("Program failed with error: %s", str(e))
        else:
            print(f"Program failed with error: {str(e)}")
        raise