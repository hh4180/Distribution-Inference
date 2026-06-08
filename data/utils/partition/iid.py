import random
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from torch.utils.data import Dataset


def iid_partition(
    ori_dataset: Dataset, num_clients: int
) -> Tuple[List[List[int]], Dict]:
    partition = {"separation": None, "data_indices": None}
    stats = {}
    data_indices = [[] for _ in range(num_clients)]
    targets_numpy = np.array(ori_dataset.targets, dtype=np.int64)
    idx = list(range(int(len(targets_numpy)*0.9)))
    random.shuffle(idx)
    size = int(len(idx) / num_clients)

    for i in range(num_clients):
        data_indices[i] = idx[size * i : size * (i + 1)]
        stats[i] = {"x": None, "y": None}
        stats[i]["x"] = len(data_indices[i])
        stats[i]["y"] = Counter(targets_numpy[data_indices[i]].tolist())

    num_samples = np.array(list(map(lambda stat_i: stat_i["x"], stats.values())))
    stats["sample per client"] = {
        "std": num_samples.mean(),
        "stddev": num_samples.std(),
    }

    partition["data_indices"] = data_indices

    return partition, stats

    # partition = {"separation": None, "data_indices": None}
    # stats = {}
    # data_indices = [[] for _ in range(num_clients)]
    # targets_numpy = np.array(ori_dataset.targets, dtype=np.int32)
    # classes_label = list(range(len(ori_dataset.classes)))
    # idx = [np.where(targets_numpy == i)[0].tolist() for i in classes_label]
    # class_samples = [[] for _ in range(len(ori_dataset.classes))]
    #
    # # num_class = [1 for j in range(len(class_samples))]
    #
    #
    # num_class = [len(idx[j]) for j in range(len(class_samples))]
    # num_class = [num * random.uniform(0.7, 1) for num in num_class]
    # num_per_class = [int(num_class[i]/num_clients) for i in range(len(class_samples))]
    #
    # for i in range(num_clients):
    #     for cls in range(len(class_samples)):
    #         selected_idx = random.sample(idx[cls], num_per_class[cls])
    #         data_indices[i] = np.concatenate(
    #             [data_indices[i], selected_idx], axis=0
    #         ).astype(np.int64)
    #         # 从类别的索引列表中移除已选择的样本
    #         # idx[cls] = list(set(idx[cls]) - set(selected_idx))
    #     data_indices[i] = data_indices[i].tolist()
    #
    # stats = {}
    # for i, idx in enumerate(data_indices):
    #     stats[i] = {"x": None, "y": None}
    #     stats[i]["x"] = len(idx)
    #     stats[i]["y"] = Counter(targets_numpy[idx].tolist())
    #
    # # 计算每个客户端的样本数统计信息
    # num_samples = np.array(list(map(lambda stat_i: stat_i["x"], stats.values())))
    # stats["sample per client"] = {
    #     "std": num_samples.mean(),
    #     "stddev": num_samples.std(),
    # }
    #
    # # 将数据索引添加到分区信息中
    # partition["data_indices"] = data_indices
    #
    # return partition, stats
