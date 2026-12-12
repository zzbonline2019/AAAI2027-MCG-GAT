import gc
import json

import nibabel
from torch.utils.data import Dataset, DataLoader
import os
import torch
import numpy as np
from sklearn.model_selection import train_test_split
import random
from configp import get_args
import platform


class AlzheimerBinaryDataset(Dataset):
    def __init__(self, MRI_path, PET_path, task_type='AD_vs_CN',
                 class1_dirs=None, class2_dirs=None, file_list=None,
                 load_preprocessed=True, preprocessed_dir="./preprocessed_data"):
        """
        阿尔兹海默症二分类数据集。
        按类别保存预处理缓存，并根据任务加载对应类别后合并。
        """
        self.MRI_path = MRI_path
        self.PET_path = PET_path
        self.task_type = task_type
        self.load_preprocessed = load_preprocessed
        self.preprocessed_dir = preprocessed_dir

        # 创建预处理目录
        os.makedirs(preprocessed_dir, exist_ok=True)

        # 任务类型配置
        if task_type == 'AD_vs_CN':
            self.class1_dirs = ['AD/']
            self.class2_dirs = ['CN/']
            self.class1_label = 1
            self.class2_label = 0
        elif task_type == 'pMCI_vs_sMCI':
            self.class1_dirs = ['pMCI/']
            self.class2_dirs = ['sMCI/']
            self.class1_label = 1
            self.class2_label = 0
        elif task_type == 'AD+pMCI_vs_CN+sMCI':
            self.class1_dirs = ['AD/', 'pMCI/']
            self.class2_dirs = ['CN/', 'sMCI/']
            self.class1_label = 1
            self.class2_label = 0
        elif task_type == 'AD_vs_MCI':
            self.class1_dirs = ['AD/']
            self.class2_dirs = ['pMCI/', 'sMCI/']
            self.class1_label = 1
            self.class2_label = 0
        # CN 与 AD+MCI 组合类别
        elif task_type == 'CN_vs_AD+MCI':
            self.class1_dirs = ['AD/', 'pMCI/', 'sMCI/']  # 类别1：AD + 所有MCI亚型
            self.class2_dirs = ['CN/']  # 类别2：健康对照组
            self.class1_label = 1
            self.class2_label = 0
        else:
            self.class1_dirs = class1_dirs if class1_dirs else []
            self.class2_dirs = class2_dirs if class2_dirs else []
            self.class1_label = 1
            self.class2_label = 0

        # 收集当前任务涉及的所有分类（去重）
        self.all_task_classes = list(set(self.class1_dirs + self.class2_dirs))
        # 优先加载预处理数据（按分类加载）
        if self.load_preprocessed:
            self._load_task_preprocessed_data()
        else:
            # 重新生成每个分类的预处理数据，再合并
            self._generate_class_preprocessed_data(file_list)
        # 过滤文件列表（如果需要）
        if file_list is not None:
            self._filter_by_file_list(file_list)

        # 打印任务数据信息
        print(f"[OK] 任务 {self.task_type} 数据加载完成")
        print(f"[INFO] 加载样本数: {len(self.labels)}, 类别1: {self.labels.count(1)}, 类别0: {self.labels.count(0)}")

    def _get_class_preprocessed_files(self, class_dir):
        """获取单个分类的预处理文件路径（mmap 友好：mri/pet 分离，paths 用 json）"""
        class_name = class_dir.strip('/')  # 去掉末尾的/，如AD/ → AD
        return {
            'mri': os.path.join(self.preprocessed_dir, f"preprocessed_{class_name}_mri.npy"),
            'pet': os.path.join(self.preprocessed_dir, f"preprocessed_{class_name}_pet.npy"),
            'paths': os.path.join(self.preprocessed_dir, f"preprocessed_{class_name}_paths.json"),
        }

    def _collect_single_class_raw_data(self, class_dir):
        """收集单个分类的原始数据路径"""
        mri_paths = []
        pet_paths = []

        mri_class_path = os.path.join(self.MRI_path, class_dir)
        pet_class_path = os.path.join(self.PET_path, class_dir)

        if os.path.exists(mri_class_path):
            mri_files = [f for f in os.listdir(mri_class_path) if not f.startswith('.')]
            for mri_file in mri_files:
                pet_file = mri_file
                pet_path = os.path.join(pet_class_path, pet_file)
                if os.path.exists(pet_path):
                    mri_paths.append(os.path.join(mri_class_path, mri_file))
                    pet_paths.append(pet_path)

        return mri_paths, pet_paths

    def _preprocess_single_class_data(self, class_dir):
        """预处理单个分类的数据并保存为 mmap 友好的格式"""
        class_name = class_dir.strip('/')
        files = self._get_class_preprocessed_files(class_dir)

        # 如果存在旧版 .npz，直接迁移到新的 .npy/.json 格式，避免重新读取原始图像
        old_npz = os.path.join(self.preprocessed_dir, f"preprocessed_{class_name}.npz")
        if os.path.exists(old_npz):
            print(f"[MIGRATE] 发现旧版 .npz，正在迁移到 mmap 格式: {old_npz}")
            try:
                data = np.load(old_npz, allow_pickle=True)
                mri_arr = data['mri']
                pet_arr = data['pet']
                paths = data['paths'].tolist()
                data.close()
                np.save(files['mri'], mri_arr)
                np.save(files['pet'], pet_arr)
                with open(files['paths'], 'w', encoding='utf-8') as f:
                    json.dump(paths, f)
                print(f"[SAVE] 分类 {class_name} 迁移完成 (样本数: {len(paths)})")
                del mri_arr, pet_arr
                gc.collect()
                return files
            except Exception as e:
                print(f"[WARN] 迁移失败，将重新预处理: {e}")

        # 收集该分类的原始数据
        mri_paths, pet_paths = self._collect_single_class_raw_data(class_dir)
        if not mri_paths:
            print(f"[WARN] 分类 {class_name} 无有效数据，跳过预处理")
            return None

        # 预处理数据
        preprocessed_mri = []
        preprocessed_pet = []
        for idx in range(len(mri_paths)):
            MRI_img = nibabel.load(mri_paths[idx]).get_fdata()
            PET_img = nibabel.load(pet_paths[idx]).get_fdata()

            # 数据归一化
            MRI_img = self.norm_img(MRI_img)
            PET_img = self.norm_img(PET_img)

            # 扩展维度 (C, H, W, D)
            MRI_img = np.expand_dims(MRI_img, axis=0)
            PET_img = np.expand_dims(PET_img, axis=0)

            preprocessed_mri.append(MRI_img)
            preprocessed_pet.append(PET_img)

            # 每处理10个样本清理一次内存
            if idx % 10 == 0:
                gc.collect()

        # 转换为numpy数组并保存
        mri_arr = np.array(preprocessed_mri, dtype=np.float32)
        pet_arr = np.array(preprocessed_pet, dtype=np.float32)
        np.save(files['mri'], mri_arr)
        np.save(files['pet'], pet_arr)
        with open(files['paths'], 'w', encoding='utf-8') as f:
            json.dump(mri_paths, f)

        print(f"[SAVE] 分类 {class_name} 预处理完成，保存至: {files['mri']}, {files['pet']} (样本数: {len(mri_paths)})")

        # 清理内存
        del preprocessed_mri, preprocessed_pet, mri_arr, pet_arr
        gc.collect()

        return files

    def _load_single_class_preprocessed_data(self, class_dir):
        """使用内存映射加载单个分类的预处理数据"""
        files = self._get_class_preprocessed_files(class_dir)
        if not all(os.path.exists(f) for f in files.values()):
            return None, None, None

        try:
            mri_data = np.load(files['mri'], mmap_mode='r')
            pet_data = np.load(files['pet'], mmap_mode='r')
            with open(files['paths'], 'r', encoding='utf-8') as f:
                paths = json.load(f)
        except Exception as e:
            print(f"[WARN] 加载分类 {class_dir.strip('/')} 预处理数据失败: {e}")
            return None, None, None

        return mri_data, pet_data, paths

    def _generate_class_preprocessed_data(self, file_list):
        """重新生成当前任务所有分类的预处理数据，然后使用 mmap 加载"""
        # 删除旧文件，强制重新生成
        for class_dir in self.class1_dirs + self.class2_dirs:
            files = self._get_class_preprocessed_files(class_dir)
            for f in files.values():
                if os.path.exists(f):
                    os.remove(f)
            self._preprocess_single_class_data(class_dir)

        # 使用 mmap 加载
        self._load_task_preprocessed_data()

    def _load_task_preprocessed_data(self):
        """使用内存映射加载当前任务所有分类的预处理数据并建立索引"""
        self.mri_arrays = []
        self.pet_arrays = []
        self.labels = []
        self.all_paths = []
        self.index_map = []  # (class_array_idx, local_idx)

        def _load_class(class_dir, label):
            mri_data, pet_data, paths = self._load_single_class_preprocessed_data(class_dir)
            if mri_data is None:
                # 若分类数据不存在，先生成再加载
                self._preprocess_single_class_data(class_dir)
                mri_data, pet_data, paths = self._load_single_class_preprocessed_data(class_dir)
            if mri_data is not None:
                class_array_idx = len(self.mri_arrays)
                self.mri_arrays.append(mri_data)
                self.pet_arrays.append(pet_data)
                for local_idx in range(len(paths)):
                    self.index_map.append((class_array_idx, local_idx))
                self.labels.extend([label] * len(paths))
                self.all_paths.extend(paths)

        # 处理第一类（标签1）
        for class_dir in self.class1_dirs:
            _load_class(class_dir, self.class1_label)

        # 处理第二类（标签0）
        for class_dir in self.class2_dirs:
            _load_class(class_dir, self.class2_label)

    def _filter_by_file_list(self, file_list):
        """根据文件列表过滤数据"""
        if not file_list or not self.all_paths:
            return

        file_set = set(file_list)
        filtered_indices = []
        for i, path in enumerate(self.all_paths):
            filename = os.path.basename(path)
            if filename in file_set:
                filtered_indices.append(i)

        # 应用过滤
        self.index_map = [self.index_map[i] for i in filtered_indices]
        self.labels = [self.labels[i] for i in filtered_indices]
        self.all_paths = [self.all_paths[i] for i in filtered_indices]

        print(f"[FILTER] 按文件列表过滤后，剩余样本数: {len(self.labels)}")

    def __getitem__(self, index):
        # 通过索引映射按需从 mmap 数组中读取单个样本
        class_array_idx, local_idx = self.index_map[index]
        MRI_img = np.array(self.mri_arrays[class_array_idx][local_idx], dtype='float32')
        PET_img = np.array(self.pet_arrays[class_array_idx][local_idx], dtype='float32')
        label = self.labels[index]

        # 仅对训练子集启用增强，验证集和测试集保持不变
        if getattr(self, 'augment', False):
            MRI_img, PET_img = self._augment(MRI_img, PET_img)

        # 转换为PyTorch张量
        MRI_tensor = torch.from_numpy(MRI_img).float()
        PET_tensor = torch.from_numpy(PET_img).float()

        return MRI_tensor, PET_tensor, label

    @staticmethod
    def _augment(mri, pet):
        """训练数据增强：
        共享随机平移(±3, np.roll) + 独立强度缩放(×0.9~1.1) + 高斯噪声(σ≤0.02)。
        两模态共享同一空间变换以保持跨模态对齐。"""
        if np.random.rand() < 0.5:
            shifts = [np.random.randint(-3, 4) for _ in range(3)]
            mri = np.roll(mri, shifts, axis=(0, 1, 2))
            pet = np.roll(pet, shifts, axis=(0, 1, 2))
        if np.random.rand() < 0.5:
            mri = mri * np.random.uniform(0.9, 1.1)
            pet = pet * np.random.uniform(0.9, 1.1)
        if np.random.rand() < 0.5:
            mri = mri + np.random.normal(0, np.random.uniform(0, 0.02), mri.shape).astype('float32')
            pet = pet + np.random.normal(0, np.random.uniform(0, 0.02), pet.shape).astype('float32')
        return mri, pet

    def __len__(self):
        return len(self.labels)

    @staticmethod
    def norm_img(img):
        """图像归一化"""
        img = img.astype('float32')
        img_max = img.max()
        if img_max == 0:
            img_max = 1.0
        img = img / img_max
        return img


def load_binary_data_split(args, MRI_path, PET_path, task_type='AD_vs_CN',
                           train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
                           random_state=42):
    """
    加载二分类数据并按 8:1:1 分层划分为训练集、验证集、测试集
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "train/val/test 比例之和必须等于 1"

    # 创建完整数据集（按分类加载预处理数据）
    full_dataset = AlzheimerBinaryDataset(
        MRI_path, PET_path, task_type,
        load_preprocessed=True,
        preprocessed_dir=args.preprocessed_data_dir
    )

    if len(full_dataset) == 0:
        raise ValueError(f"没有找到{task_type}任务的数据")

    # 获取所有文件的索引和标签
    indices = np.arange(len(full_dataset))
    labels = np.array(full_dataset.labels)

    # 打印数据集整体信息
    print(f"\n{task_type} 数据集信息:")
    print(f"总样本数: {len(full_dataset)}")
    total_dist = {0: np.sum(labels == 0), 1: np.sum(labels == 1)}
    print(f"整体类别分布: 类别0: {total_dist[0]}, 类别1: {total_dist[1]}")

    # 第一次划分：train vs temp(val+test)
    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        stratify=labels,
        random_state=random_state
    )

    # 第二次划分：val vs test
    val_ratio_of_temp = val_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1 - val_ratio_of_temp),
        stratify=labels[temp_idx],
        random_state=random_state
    )

    # 创建训练集、验证集、测试集
    train_dataset = torch.utils.data.Subset(full_dataset, train_idx)
    val_dataset = torch.utils.data.Subset(full_dataset, val_idx)
    test_dataset = torch.utils.data.Subset(full_dataset, test_idx)

    # 根据操作系统设置DataLoader参数
    is_windows = platform.system() == "Windows"
    num_workers = 0
    # num_workers=0 时，多进程相关参数必须关闭；非 Windows 且多进程时才可开启
    persistent_workers = (num_workers > 0) and (not is_windows)
    prefetch_factor = 2 if (num_workers > 0 and not is_windows) else None
    multiprocessing_context = None if (is_windows or num_workers == 0) else 'fork'

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,  # 只有GPU可用时才pin_memory
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        drop_last=True,
        multiprocessing_context=multiprocessing_context,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        multiprocessing_context=multiprocessing_context
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        multiprocessing_context=multiprocessing_context
    )

    # 检查类别分布
    def get_class_distribution(subset_indices):
        subset_labels = labels[subset_indices]
        return {0: np.sum(subset_labels == 0), 1: np.sum(subset_labels == 1)}

    print(f"\n数据集划分:")
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")

    train_dist = get_class_distribution(train_idx)
    val_dist = get_class_distribution(val_idx)
    test_dist = get_class_distribution(test_idx)

    print(f"训练集类别分布: 类别0: {train_dist[0]}, 类别1: {train_dist[1]}")
    print(f"验证集类别分布: 类别0: {val_dist[0]}, 类别1: {val_dist[1]}")
    print(f"测试集类别分布: 类别0: {test_dist[0]}, 类别1: {test_dist[1]}")

    return train_loader, val_loader, test_loader
