import argparse
import datetime
from component.detector import Detector
from utils import seed_all, getseedsAndtruecom, writerResToFile


def run(args):
    '''
    开始处理
    @param args: 全局参数
    '''
    seeds, com_indexs = getseedsAndtruecom(args, args.dataset)
    print(f"Number of seeds: {len(seeds)}")

    # 运行指定数量的种子节点
    num_to_run = min(args.search_size, len(seeds))
    for i in range(num_to_run):
        print(f"\n{'='*60}")
        print(f"Processing seed {i+1}/{num_to_run}")
        print(f"{'='*60}")
        seed, com_index = seeds[i], com_indexs[i]
        detector = Detector(args, seed, com_index, perturbed_data=args.perturbed_data)
        res = detector.detect()
        writerResToFile(args, res)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='twitter')
    parser.add_argument('--root', type=str, default='datasets')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train_size', type=int, default=100)
    parser.add_argument('--k_ego_subG', type=int, default=3)
    parser.add_argument('--perturbed_data', type=str, default=None,
                        help='Path to perturbed data directory (e.g., ../../data/ACM_masked/marginal)')
    parser.add_argument('--sparsify_topk', type=int, default=None,
                        help='Dense meta-path top-k sparsification (keep top-k neighbors per node); '
                             'None=no sparsify. Recommended: 50 for ACM/DBLP')

    # Model
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--g_lr', type=float, default=1e-2)

    # Train
    parser.add_argument('--g_batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--search_size', type=int, default=1)
    parser.add_argument('--si', type=float, default=0.9)      # 测试相似度用
    parser.add_argument('--resfileName', type=str, default='sp_cluster')
    parser.add_argument('--ablation', type=int, default=0)
    parser.add_argument('--k', type=int, default=2)


    args = parser.parse_args()
    seed_all(args.seed)

    print('= ' * 20)
    now = datetime.datetime.now()
    print('##  Starting Time:', now.strftime("%Y-%m-%d %H:%M:%S"), flush=True)

    args.train_size = 100   # 训练集社区数量
    # 只运行指定的数据集，或者使用命令行参数
    if hasattr(args, 'dataset') and args.dataset:
        datasets = [args.dataset]
    else:
        datasets = ['acm', 'dblp', 'imdb_new']  # 异构图数据集

    for dataset in datasets:
        args.dataset = dataset
        run(args)

    print('## Finishing Time:', datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    print('= ' * 20)