# -*- coding: utf-8 -*-
"""
MCG-GAT 两任务训练脚本
协议：
  1. 按被试分层划分 80% 外层训练集、20% 独立测试集
  2. 在外层训练集内进行 5 折交叉验证，按验证集 AUC 选模，测试集不参与选模
  3. 两阶段训练：阶段一联合训练 encoder 与线性探针；阶段二解冻 encoder 小学习率微调
  4. AdamW，初始学习率 1e-3，30 epochs，前 5 epochs 线性 warm-up 后余弦退火
  5. AD 每个 epoch 使用折内训练集 NC 重建健康原型；pMCI 任务使用固定 CN 健康原型
支持按时间片保存断点并续训，各折结果分别保存。
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Net'))

from dataloader import AlzheimerBinaryDataset  # noqa: E402
from Backbone_MCG_GAT import Backbone  # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class CNReferenceDataset(Dataset):
    """pMCI vs sMCI 任务专用：从预处理缓存加载全部 CN 样本用于构建健康原型（label=0）。"""

    def __init__(self, preprocessed_dir, class_name='CN'):
        self.mri = np.load(os.path.join(preprocessed_dir, f'preprocessed_{class_name}_mri.npy'), mmap_mode='r')
        self.pet = np.load(os.path.join(preprocessed_dir, f'preprocessed_{class_name}_pet.npy'), mmap_mode='r')

    def __len__(self):
        return self.mri.shape[0]

    def __getitem__(self, idx):
        return (torch.from_numpy(np.array(self.mri[idx])).float(),
                torch.from_numpy(np.array(self.pet[idx])).float(), 0)


@torch.no_grad()
def build_healthy_reference(model, loader):
    """论文 §3.3 Eq.(6)：NC 样本单次无梯度前向，累积各层 x_intra 均值作为健康原型。"""
    model.MCG_GAT.reset_healthy_buffers()
    was_training = model.training
    model.eval()
    for mri, pet, y in loader:
        model.build_healthy_reference(mri.to(DEVICE), pet.to(DEVICE), y.to(DEVICE))
    counts = [int(l.healthy_count_buffer.item()) for l in model.MCG_GAT.gcn_layers]
    print(f'  [REF] 健康原型已构建, 各层NC计数: {counts}')
    if was_training:
        model.train()


@torch.no_grad()
def evaluate(model, loader, mci_task):
    """以 0.5 为分类阈值计算 ACC、SEN、SPE，并根据预测概率计算 AUC。"""
    model.eval()
    ys, probs = [], []
    for mri, pet, y in loader:
        # MCI 任务：batch 内无 NC，y 全置 1 → 仅健康锚点参与 NC 对（论文选择性一致约束）
        y_rel = torch.ones_like(y) if mci_task else y
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits, _ = model(mri.to(DEVICE), pet.to(DEVICE), y_rel.to(DEVICE))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    ys = np.concatenate(ys)
    probs = np.concatenate(probs)
    if not np.isfinite(probs).all():
        print(f'  [WARN] 评估输出含NaN/Inf ({np.sum(~np.isfinite(probs))}个)，已用0.5替代')
        probs = np.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(ys, preds) * 100
    tn, fp, fn, tp = confusion_matrix(ys, preds, labels=[0, 1]).ravel()
    sen = tp / max(tp + fn, 1) * 100
    spe = tn / max(tn + fp, 1) * 100
    auc = roc_auc_score(ys, probs)
    return {'ACC': acc, 'SEN': sen, 'SPE': spe, 'AUC': auc}


class LinearProbe(nn.Module):
    """阶段一线性探针：拼接全部 patch 特征 → 线性分类（论文 §4.1.2）。"""

    def __init__(self, num_patches=160, dim=128, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(num_patches * dim, num_classes)

    def forward(self, model, mri, pet):
        x1, x2 = model.multimodal_feature(mri, pet)
        feat = torch.cat([x1, x2], dim=1).reshape(mri.shape[0], -1)
        return self.fc(feat)


def make_loader(dataset, indices, batch_size, shuffle, augment=False):
    if augment:
        import copy
        dataset = copy.copy(dataset)  # 浅拷贝共享 mmap 数组，仅独立 augment 标志
        dataset.augment = True
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=shuffle)


def save_ckpt(path, **kwargs):
    torch.save(kwargs, path)


def load_ckpt(path):
    return torch.load(path, map_location=DEVICE, weights_only=False) if os.path.exists(path) else None


def train(args, task_dataset, train_idx, val_idx, test_idx, ref_loader_fixed):
    run_dir = os.path.join(args.run_root, args.task)
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, 'metrics.json')
    if os.path.exists(metrics_path):
        print(f'[SKIP] {args.task} 已完成，指标:')
        print(json.dumps(json.load(open(metrics_path)), indent=2))
        return

    train_loader = make_loader(task_dataset, train_idx, args.batch_size, True,
                               augment=bool(args.augment))
    val_loader = make_loader(task_dataset, val_idx, args.batch_size, False)
    test_loader = make_loader(task_dataset, test_idx, args.batch_size, False)
    # AD 任务：健康原型只来自训练集中的 NC（label 0）
    train_labels = np.array(task_dataset.labels)[train_idx]
    nc_train_idx = train_idx[train_labels == 0]
    ref_loader_ad = make_loader(task_dataset, nc_train_idx, args.batch_size, False)

    _ps = tuple(int(v) for v in args.patch_size.split(','))
    # 默认 25×25×25 patch：每模态 80 个节点，拼接后图中共 160 个节点
    model = Backbone(input_shape=(105, 125, 105), patch_size=_ps,
                     router_norm=bool(args.router_norm), router_mode=args.router_mode).to(DEVICE)
    # 可选从其他任务加载 encoder 权重；断点恢复时会覆盖初始化权重
    if args.init_encoder_from:
        src = torch.load(args.init_encoder_from, map_location=DEVICE, weights_only=False)
        src_state = src['best']['state'] if isinstance(src, dict) and src.get('best') else src.get('model', src)
        enc_state = {k: v for k, v in src_state.items() if k.startswith('multimodal_feature.')}
        model.load_state_dict(enc_state, strict=False)
        print(f'[INIT] 迁移 encoder 自 {args.init_encoder_from}: {len(enc_state)} 键')
    t0 = time.time()
    # 按训练集类别频率设置交叉熵权重
    _tl = np.array(task_dataset.labels)[train_idx]
    _n0, _n1 = int((_tl == 0).sum()), int((_tl == 1).sum())
    cls_weight = torch.tensor([len(_tl) / (2 * _n0), len(_tl) / (2 * _n1)],
                              dtype=torch.float32, device=DEVICE)
    ce = nn.CrossEntropyLoss(weight=cls_weight)
    print(f'[CE] 类别权重: label0={cls_weight[0]:.3f} label1={cls_weight[1]:.3f} (train 0:{_n0} 1:{_n1})')
    # MCI 批次不包含 NC，健康一致性损失权重设为 0
    lmbda_eff = 0.0 if args.task == 'pMCI_vs_sMCI' else args.lmbda
    print(f'[LOSS] λ_effective = {lmbda_eff}')

    # ===================== 阶段一：encoder + 线性探针 =====================
    ckpt1_path = os.path.join(run_dir, 'ckpt_stage1.pt')
    probe = LinearProbe(num_patches=2 * model.MCG_GAT.num_patches).to(DEVICE)
    params = list(model.multimodal_feature.parameters()) + list(probe.parameters())
    opt1 = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sch1 = get_warmup_cosine_scheduler(opt1, args.warmup, args.pre_epochs)
    start_epoch = 0
    ck = load_ckpt(ckpt1_path)
    if ck:
        model.load_state_dict(ck['model'], strict=False)  # 按可用参数恢复模型状态
        probe.load_state_dict(ck['probe'])
        opt1.load_state_dict(ck['opt'])
        sch1.load_state_dict(ck['sch'])
        start_epoch = ck['epoch'] + 1
        print(f'[RESUME] 阶段一从 epoch {start_epoch} 继续')

    for epoch in range(start_epoch, args.pre_epochs):
        model.train()
        probe.train()
        tot_loss, nb = 0.0, 0
        max_batches = len(train_loader)
        for bi, (mri, pet, y) in enumerate(train_loader):
            if bi >= max_batches:
                break
            mri, pet, y = mri.to(DEVICE), pet.to(DEVICE), y.to(DEVICE)
            # bf16 混合精度：batch=8 fp32 超过16GB显存；bf16保住论文语义的batch大小
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = probe(model, mri, pet)
                loss = ce(logits, y)
            opt1.zero_grad()
            loss.backward()
            opt1.step()
            tot_loss += loss.item()
            nb += 1
        sch1.step()
        print(f'[S1][ep{epoch + 1}/{args.pre_epochs}] loss={tot_loss / max(nb, 1):.4f} '
              f'lr={sch1.get_last_lr()[0]:.2e} elapsed={time.time() - t0:.0f}s', flush=True)
        save_ckpt(ckpt1_path, model=model.state_dict(), probe=probe.state_dict(),
                  opt=opt1.state_dict(), sch=sch1.state_dict(), epoch=epoch)
        if time.time() - t0 > args.max_seconds:
            print('[TIME] 时间片用完，已保存断点，下次继续')
            return

    # ===================== 阶段二：训练 MCG-GAT，可选解冻 encoder 微调 =====================
    if args.unfreeze_encoder:
        enc_params = [p for n, p in model.named_parameters() if n.startswith('multimodal_feature')]
        other = [p for n, p in model.named_parameters() if not n.startswith('multimodal_feature')]
        trainable = enc_params + other
        opt2 = torch.optim.AdamW([
            {'params': enc_params, 'lr': args.encoder_lr},
            {'params': other, 'lr': args.lr},
        ], weight_decay=args.weight_decay)
        print(f'[S2] 解冻 encoder: encoder_lr={args.encoder_lr}, gat_lr={args.lr}')
    else:
        for p in model.multimodal_feature.parameters():
            p.requires_grad = False
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt2 = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sch2 = get_warmup_cosine_scheduler(opt2, args.warmup, args.epochs)

    ckpt2_path = os.path.join(run_dir, 'ckpt_stage2.pt')
    best = {'AUC': -1.0, 'epoch': -1, 'state': None, 'val': None}
    topk = []  # 保存验证 AUC 最高的 K 组权重
    start_epoch = 0
    ck = load_ckpt(ckpt2_path)
    if ck:
        model.load_state_dict(ck['model'])
        opt2.load_state_dict(ck['opt'])
        sch2.load_state_dict(ck['sch'])
        start_epoch = ck['epoch'] + 1
        best = ck['best']
        topk = ck.get('topk', [])
        # 断点恢复后将最佳权重和 Top-K 权重统一移至 CPU
        if best.get('state') is not None:
            best['state'] = {k: v.cpu() for k, v in best['state'].items()}
        topk = [{**t, 'state': {k: v.cpu() for k, v in t['state'].items()}} for t in topk]
        print(f'[RESUME] 阶段二从 epoch {start_epoch} 继续, 当前最优AUC={best["AUC"]:.4f}')

    ref_loader = ref_loader_fixed if args.task == 'pMCI_vs_sMCI' else ref_loader_ad
    if start_epoch == 0:
        # 阶段二开始前建一次原型（pMCI任务此后固定；AD任务每epoch重建）
        build_healthy_reference(model, ref_loader)

    mci_task = args.task == 'pMCI_vs_sMCI'
    for epoch in range(start_epoch, args.epochs):
        if args.task == 'AD_vs_CN':
            build_healthy_reference(model, ref_loader)  # 论文 §4.1.2：AD 任务动态重算
        model.train()
        tot_ce, tot_h, nb = 0.0, 0.0, 0
        max_batches = len(train_loader)
        for bi, (mri, pet, y) in enumerate(train_loader):
            if bi >= max_batches:
                break
            mri, pet, y = mri.to(DEVICE), pet.to(DEVICE), y.to(DEVICE)
            y_rel = torch.ones_like(y) if mci_task else y
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits, loss_h = model(mri, pet, y_rel)
                loss_ce = ce(logits, y)
                loss = loss_ce + lmbda_eff * loss_h
            opt2.zero_grad()
            loss.backward()
            if not torch.isfinite(loss):
                print(f'  [WARN] ep{epoch + 1} batch{bi}: 非有限loss，跳过本次更新')
                opt2.zero_grad()
                continue
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt2.step()
            tot_ce += loss_ce.item()
            tot_h += float(loss_h)
            nb += 1
        sch2.step()

        val_metrics = evaluate(model, val_loader, mci_task)
        marker = ''
        cur_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if val_metrics['AUC'] > best['AUC']:
            best = {'AUC': val_metrics['AUC'], 'epoch': epoch,
                    'state': cur_state,
                    'val': val_metrics}
            marker = ' *BEST*'
        # 按验证 AUC 维护 Top-K 权重
        topk.append({'AUC': val_metrics['AUC'], 'epoch': epoch, 'state': cur_state})
        topk = sorted(topk, key=lambda d: -d['AUC'])[:args.topk]
        print(f'[S2][ep{epoch + 1}/{args.epochs}] CE={tot_ce / max(nb, 1):.4f} '
              f'Lh={tot_h / max(nb, 1):.4f} | val ACC={val_metrics["ACC"]:.2f} AUC={val_metrics["AUC"]:.4f}{marker} '
              f'elapsed={time.time() - t0:.0f}s', flush=True)
        save_ckpt(ckpt2_path, model=model.state_dict(), opt=opt2.state_dict(),
                  sch=sch2.state_dict(), epoch=epoch, best=best, topk=topk)
        if time.time() - t0 > args.max_seconds:
            print('[TIME] 时间片用完，已保存断点，下次继续')
            return

    # ===================== 收尾：Top-K 权重平均，按验证 AUC 选最终模型 =====================
    def avg_states(states):
        out = {}
        for k in states[0]:
            vs = [s[k] for s in states]
            if vs[0].is_floating_point():
                out[k] = torch.stack([v.float() for v in vs]).mean(0).to(vs[0].dtype)
            else:
                out[k] = vs[0]
        return out

    candidates = [('best_single', best['state'])]
    if len(topk) >= 2:
        candidates.append(('topk_avg', avg_states([t['state'] for t in topk])))
    win_name, win_state, win_val, win_metrics = None, None, -1.0, None
    for name, state in candidates:
        if state is None:
            continue
        model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()})
        build_healthy_reference(model, ref_loader)  # 原型随权重重建，保持一致协议
        vm = evaluate(model, val_loader, mci_task)
        print(f'[SELECT] {name}: val AUC={vm["AUC"]:.4f} ACC={vm["ACC"]:.2f}')
        if vm['AUC'] > win_val:
            win_name, win_state, win_val, win_metrics = name, state, vm['AUC'], vm
    print(f'[SELECT] 最终采用: {win_name} (top-{args.topk} 平均候选: {[t["epoch"] + 1 for t in topk]})')

    model.load_state_dict({k: v.to(DEVICE) for k, v in win_state.items()})
    build_healthy_reference(model, ref_loader)
    test_metrics = evaluate(model, test_loader, mci_task)
    result = {'task': args.task, 'best_epoch': best['epoch'], 'selected': win_name,
              'val': best['val'], 'selected_val': win_metrics, 'test': test_metrics}
    with open(metrics_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'[DONE] {win_name} best_ep={best["epoch"] + 1} test: '
          f'ACC={test_metrics["ACC"]:.2f} SEN={test_metrics["SEN"]:.2f} '
          f'SPE={test_metrics["SPE"]:.2f} AUC={test_metrics["AUC"]:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='AD_vs_CN', choices=['AD_vs_CN', 'pMCI_vs_sMCI'])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--pre_epochs', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lmbda', type=float, default=1.0)
    parser.add_argument('--router_norm', type=int, default=0, help='Router输入按层幅值归一，1开0关')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='AdamW权重衰减')
    parser.add_argument('--topk', type=int, default=3, help='收尾Top-K权重平均，1=仅最优单点')
    parser.add_argument('--unfreeze_encoder', action='store_true', help='阶段二解冻encoder并以较小学习率微调')
    parser.add_argument('--encoder_lr', type=float, default=1e-4, help='解冻时encoder的学习率')
    parser.add_argument('--init_encoder_from', default='', help='从指定checkpoint加载encoder初始化权重')
    parser.add_argument('--augment', action='store_true', help='训练集增强：平移、强度缩放和高斯噪声')
    parser.add_argument('--router_mode', default='original', choices=['original', 'gate'],
                        help='路由方式：softmax选择或sigmoid独立门控')
    parser.add_argument('--patch_size', default='25,25,25', help='3D patch尺寸，默认每模态80个patch')
    parser.add_argument('--n_folds', type=int, default=5, help='外层训练集内的交叉验证折数')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_seconds', type=float, default=270)
    parser.add_argument('--run_root', default='runs')
    # 数据路径使用相对目录，实际位置可通过命令行参数覆盖
    parser.add_argument('--mri_path', default='./dataset/mribrfiv/')
    parser.add_argument('--pet_path', default='./dataset/petmkfiv/')
    parser.add_argument('--preprocessed_dir', default='./dataset/preprocessed_data/')
    args = parser.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True   # 启用 cuDNN 自动算子选择
    print(f'[CFG] {vars(args)}', flush=True)

    task_dataset = AlzheimerBinaryDataset(
        args.mri_path, args.pet_path, args.task,
        load_preprocessed=True, preprocessed_dir=args.preprocessed_dir)

    labels = np.array(task_dataset.labels)
    all_idx = np.arange(len(task_dataset))
    # 先隔离独立测试集，再只在外层训练集内进行交叉验证
    outer_train_idx, test_idx = train_test_split(
        all_idx, test_size=0.2, stratify=labels, random_state=args.seed)
    print(f'[SPLIT] outer_train={len(outer_train_idx)} independent_test={len(test_idx)} '
          f'(subject-level, stratified 80%/20%)')

    ref_loader_fixed = None
    if args.task == 'pMCI_vs_sMCI':
        cn_set = CNReferenceDataset(args.preprocessed_dir, 'CN')
        ref_loader_fixed = DataLoader(cn_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(f'[REF] pMCI任务健康原型来源: 全部CN ({len(cn_set)}例), 固定不更新')

    try:
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        fold_results = []
        for fold, (train_local, val_local) in enumerate(
                skf.split(outer_train_idx, labels[outer_train_idx]), start=1):
            train_idx = outer_train_idx[train_local]
            val_idx = outer_train_idx[val_local]
            fold_args = argparse.Namespace(**vars(args))
            fold_args.run_root = os.path.join(args.run_root, f'fold_{fold}')
            fold_metrics_path = os.path.join(fold_args.run_root, args.task, 'metrics.json')
            print(f'[CV] fold={fold}/{args.n_folds} train={len(train_idx)} '
                  f'val={len(val_idx)} independent_test={len(test_idx)}', flush=True)

            # 每折执行完整两阶段训练，独立测试集不参与选模
            train(fold_args, task_dataset, train_idx, val_idx, test_idx, ref_loader_fixed)
            if not os.path.exists(fold_metrics_path):
                print(f'[CV] fold={fold} 尚未完成，重跑原命令将从当前断点继续', flush=True)
                return
            with open(fold_metrics_path) as f:
                fold_metrics = json.load(f)
            fold_results.append({
                'fold': fold,
                'best_epoch': fold_metrics['best_epoch'],
                'selected': fold_metrics['selected'],
                'val': fold_metrics.get('selected_val', fold_metrics['val']),
                'test': fold_metrics['test'],
            })

        # 仅使用五折验证AUC选择最终折模型，不使用测试指标选折或调参
        best_fold = max(fold_results, key=lambda r: r['val']['AUC'])
        # 汇总五折验证指标的均值和样本标准差，测试指标不参与汇总或选择
        cv_val = {}
        for metric in ['ACC', 'SEN', 'SPE', 'AUC']:
            values = [r['val'][metric] for r in fold_results]
            cv_val[metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values, ddof=1)),
                'vals': values,
            }
        summary = {
            'task': args.task,
            'protocol': '80% outer train / 20% independent test; 5-fold CV inside outer train',
            'seed': args.seed,
            'n_folds': args.n_folds,
            'selection': 'maximum fold selected_val.AUC; test metrics are not used for selection',
            'selected_fold': best_fold['fold'],
            'selected': best_fold['selected'],
            'best_epoch': best_fold['best_epoch'],
            'cv_val': cv_val,
            'val': best_fold['val'],
            'test': best_fold['test'],
            'folds': fold_results,
        }
        summary_dir = os.path.join(args.run_root, args.task)
        os.makedirs(summary_dir, exist_ok=True)
        with open(os.path.join(summary_dir, 'metrics.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print(f'[CV DONE] selected_fold={best_fold["fold"]} '
              f'val AUC={best_fold["val"]["AUC"]:.4f} '
              f'test ACC={best_fold["test"]["ACC"]:.2f} AUC={best_fold["test"]["AUC"]:.4f}', flush=True)
    except KeyboardInterrupt:
        # epoch 断点重续：ckpt 在每个 epoch 末落盘，中断时断点即最近完整 epoch，重跑原命令即可无损续跑
        print('\n[INTERRUPT] 被中断，最近完整 epoch 断点已保存，重跑原命令自动续跑', flush=True)
        sys.exit(0)


if __name__ == '__main__':
    main()
