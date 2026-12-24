import torch
from utils import f1_score_calculation, load_query_n_gt, cosin_similarity, get_gt_legnth, evaluation
import argparse
import numpy as np
from tqdm import tqdm
from numpy import *
import time
import json
from pathlib import Path
from masked_metrics import evaluate_masked

def parse_args():
    """
    Generate a parameters parser.
    """
    # parse parameters
    parser = argparse.ArgumentParser()
    # main parameters
    parser.add_argument('--dataset', type=str, default='cora', help='dataset name')
    parser.add_argument('--embedding_tensor_name', type=str, help='embedding tensor name')
    parser.add_argument('--EmbeddingPath', type=str, default='./pretrain_result/', help='embedding path')
    parser.add_argument('--topk', type=int, default=400, help='the number of nodes selected.')
    parser.add_argument('--perturbed_data', type=str, default=None,
                        help='遮蔽记录目录；默认使用 dataset/<dataset>/ 中的副本')
    parser.add_argument('--metrics_output', type=str, default=None,
                        help='指标 JSON 路径；默认保存在嵌入目录，文件名以 _global_metrics.json 结尾')

    return parser.parse_args()

def subgraph_density_controled(candidate_score, graph_score):
    
    weight_gain = (sum(candidate_score)-sum(graph_score)*(len(candidate_score)**1)/(len(graph_score)**1))/(len(candidate_score)**0.50)
    return weight_gain

def GlobalSearch(query_index, graph_score):

    candidates = query_index
    selected_candidate = candidates

    graph_score=np.array(graph_score)
    max2min_index = np.argsort(-graph_score)
    
    startpoint = 0
    endpoint = int(0.50*len(max2min_index))
    if endpoint >= 10000:
        endpoint = 10000
    
    while True:
        candidates_half = query_index+[max2min_index[i] for i in range(0, int((startpoint+endpoint)/2))]
        candidate_score_half = [graph_score[i] for i in candidates_half]
        candidates_density_half = subgraph_density_controled(candidate_score_half, graph_score)

        candidates = query_index+[max2min_index[i] for i in range(0, endpoint)]
        candidate_score = [graph_score[i] for i in candidates]
        candidates_density = subgraph_density_controled(candidate_score, graph_score)

        if candidates_density>= candidates_density_half:
            startpoint = int((startpoint+endpoint)/2)
            endpoint = endpoint
        else:
            startpoint = startpoint
            endpoint = int((startpoint+endpoint)/2)
        
        if startpoint == endpoint or startpoint+1 == endpoint:
            break

    selected_candidate = query_index+[max2min_index[i] for i in range(0, startpoint)] 
    
    return selected_candidate

if __name__ == "__main__":
    args = parse_args()
    print(args)


    # 设置 embedding_tensor_name 的默认值
    if args.embedding_tensor_name is None:
        args.embedding_tensor_name = args.dataset
    

    embedding_tensor = torch.from_numpy(np.load(args.EmbeddingPath + args.embedding_tensor_name + '.npy'))
    
    # load queries and labels
    query, labels = load_query_n_gt("./dataset/", args.dataset, embedding_tensor.shape[0])
    mask_dir = Path(args.perturbed_data) if args.perturbed_data else Path('dataset') / args.dataset
    deleted_path = mask_dir / 'edges_deleted.npy'
    if (args.perturbed_data or '_masked_' in args.dataset) and not deleted_path.is_file():
        raise FileNotFoundError(f'缺少遮蔽记录: {deleted_path}，请用 --perturbed_data 指定对应的原始遮蔽目录')
    deleted_edges = np.load(deleted_path, allow_pickle=False) if deleted_path.is_file() else None

    start = time.time()
    query_feature = torch.mm(query, embedding_tensor) # (query_num, embedding_dim)
    
    query_num = torch.sum(query, dim=1)
    query_feature = torch.div(query_feature, query_num.view(-1, 1))
    
    # cosine similarity
    print(query_feature.shape, embedding_tensor.shape)
    
    query_score = cosin_similarity(query_feature, embedding_tensor) # (query_num, node_num)
    query_score = torch.nn.functional.normalize(query_score, dim=1, p=1)

    print("query_score.shape: ", query_score.shape)

    y_pred = torch.zeros_like(query_score)
    for i in tqdm(range(query_score.shape[0])):
        query_index = (torch.nonzero(query[i]).squeeze()).reshape(-1)

        selected_candidates = GlobalSearch(query_index.tolist(), query_score[i].tolist()) 
        for j in range(len(selected_candidates)):
            y_pred[i][selected_candidates[j]] = 1
        
    end = time.time()
    print("The global search using time: {:.4f}".format(end-start)) 
    print("The global search using time (one query): {:.4f}".format((end-start)/query_feature.shape[0])) 
    precision, recall, f1_score, jaccard = f1_score_calculation(y_pred.int(), labels.int())

    print("Precision: {:.4f}".format(precision))
    print("Recall: {:.4f}".format(recall))
    print("F1 score: {:.4f}".format(f1_score))
    print("Jaccard: {:.4f}".format(jaccard))

    if deleted_edges is not None:
        rows, summary = evaluate_masked(y_pred.cpu().numpy(), labels.cpu().numpy(), deleted_edges)
        print('\n遮蔽恢复指标（均值 ± 查询间标准差）:')
        for key, title in [('ARR', '对抗恢复率'), ('MDR', '遮蔽检测率，EDA端点覆盖代理'),
                           ('ACS', '对抗社区得分')]:
            print('{} ({}): {:.4f} ± {:.4f}'.format(key, title, summary[key]['mean'], summary[key]['std']))
        print('口径: MDR仅计算删除边的两端点覆盖，不是独立边检测，不计新增边；ACS意图对齐度=0。')
        output = Path(args.metrics_output) if args.metrics_output else Path(args.EmbeddingPath) / (args.embedding_tensor_name + '_global_metrics.json')
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(dataset=args.dataset, embedding=str(Path(args.EmbeddingPath) / (args.embedding_tensor_name + '.npy')),
                       deleted_edges_source=str(deleted_path.resolve()), deleted_edge_count=len(deleted_edges),
                       protocol='EDA-GCL community_search.py compatibility; native TransZero GlobalSearch',
                       MDR_definition='unique ordered deleted edges with both endpoints predicted / deleted edge row count; added edges excluded',
                       ACS_definition='0.4*F1+0.4*ARR; intent alignment=0; returns 0 if no deleted edges, matching EDA',
                       std_definition='population standard deviation across queries, not training seeds',
                       summary=summary, per_query=[dict(query_nodes=torch.nonzero(query[i]).reshape(-1).tolist(), **row)
                                                   for i, row in enumerate(rows)])
        with output.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print('指标已保存: {}'.format(output))
