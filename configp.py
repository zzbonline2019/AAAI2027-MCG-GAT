"""数据目录、类别目录及通用数据加载参数。"""

import argparse


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--AD_dir', type=str,
                        help='subfloder of train or test dataset', default='AD/')
    parser.add_argument('--CN_dir', type=str,
                        help='subfloder of train or test dataset', default='CN/')
    parser.add_argument('--MCI_dir', type=str,
                        help='subfloder of train or test dataset', default='MCI/')
    parser.add_argument('--PMCI_dir', type=str,
                        help='subfloder of train or test dataset', default='PMCI/')
    parser.add_argument('--SMCI_dir', type=str,
                        help='subfloder of train or test dataset', default='SMCI/')

    parser.add_argument('--class_num', type=int, help='class_num', default=2)
    parser.add_argument('--seed', type=int, help='Seed', default=42)
    parser.add_argument('--gpu', type=str, help='GPU ID', default='0')
    parser.add_argument('--train_root_path_PET', type=str, help='Root path for train dataset',
                        default='./dataset/petmkfiv/')
    parser.add_argument('--train_root_path_MRI', type=str, help='Root path for train dataset',
                        default='./dataset/mribrfiv/')
    parser.add_argument('--batch_size', type=int, help='batch_size of data', default=8)
    parser.add_argument('--nepoch', type=int, help='Total epoch num', default=30)
    parser.add_argument('--nepoch_mci', type=int, help='Total epoch num', default=30)
    parser.add_argument('--preprocessed_data_dir', type=str, help='preprocessed data dir',
                        default='./dataset/preprocessed_data/')
    return parser.parse_args()
