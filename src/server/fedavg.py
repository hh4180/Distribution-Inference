import math
from matplotlib import pyplot as plt
import numpy as np
from opacus.validators import ModuleValidator
from torch.optim import SGD, Adam
import torch.nn as nn
from torchvision.transforms import Compose, Normalize
import torch.nn.functional as F
import pickle
import sys
import json
import os
import random
from argparse import Namespace
from collections import OrderedDict
from copy import deepcopy
from typing import Dict, List
from scipy.optimize import nnls
from scipy.stats import entropy
import torch
from torch.utils.data import Subset, DataLoader
from visdom import Visdom
from path import Path
from rich.console import Console
from rich.progress import track
from tqdm import tqdm
from torchvision import models, transforms
from scipy.stats import entropy, wasserstein_distance
from scipy import stats

_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)


from data.utils.constants import MEAN, STD
from data.utils.datasets import DATASETS
from src.config.utils import LOG_DIR, fix_random_seed, trainable_params
from src.config.models import MODEL_DICT
from src.config.args import get_fedavg_argparser
from src.client.fedavg import FedAvgClient
from src.config.resnet import ResNet18
from src.config.vgg import VGG




# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
class FedAvgServer:
    def __init__(
            self,
            algo: str = "FedAvg",
            args: Namespace = None,
            unique_model=False,
            default_trainer=True,
    ):

        self.args = get_fedavg_argparser().parse_args() if args is None else args

        self.delta = 1e-5
        self.sigma = 0
        self.algo = algo
        self.unique_model = unique_model
        fix_random_seed(self.args.seed)


        self.dataset_type = ''
        if self.args.alpha != 0:  # Dirichlet(alpha)
            self.dataset_type = 'a=' + str(self.args.alpha)
        elif self.args.classes != 0:  # randomly assign classes
            self.dataset_type = 'c=' + str(self.args.classes)
        else:
            self.dataset_type = 'iid'

        # print(self.dataset_type)

        with open(_PROJECT_DIR / "data" / self.args.dataset / "args_" + self.dataset_type + ".json", "r") as f:
            self.args.dataset_args = json.load(f)

        # get client party info
        self.train_clients: List[int] = None
        self.test_clients: List[int] = None
        self.client_num_in_total: int = None
        try:
            partition_path = _PROJECT_DIR / "data" / self.args.dataset / "partition_" + self.dataset_type + ".pkl"
            with open(partition_path, "rb") as f:
                partition = pickle.load(f)
        except:
            raise FileNotFoundError(f"Please partition {args.dataset} first.")
        self.train_clients = partition["separation"]["train"]
        self.test_clients = partition["separation"]["test"]
        self.client_num_in_total = partition["separation"]["total"]
        data_indices: List[List[int]] = partition["data_indices"]
        self.data_indices = data_indices
        
        if self.args.dp_epsilon != 0:
            self.dataset_type += "_dp=" + str(self.args.dp_epsilon)

        # init model(s) parameters
        self.device = torch.device(
            "cuda" if self.args.server_cuda and torch.cuda.is_available() else "cpu"
        )
        # self.model = MODEL_DICT[self.args.model](self.args.dataset).to(self.device)
        if self.args.dataset == "fer2013":
            self.model = VGG('VGG16').to(self.device)
        elif self.args.dataset == "cifar10":
            self.model = ResNet18(10).to(self.device)
        elif self.args.dataset == "food101":
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 15)  # 修改最后一层
        
            # self.model = models.resnet18(weights=True).to(self.device)
            self.model = model.to(self.device)
        else:
            self.model = MODEL_DICT[self.args.model](self.args.dataset).to(self.device)
        
        # self.model.load_state_dict(torch.load('model.pth'))


        # self.model.check_avaliability() 
        self.trainable_params_name, init_trainable_params = trainable_params(
            self.model, requires_name=True
        )


        self.global_params_dict: OrderedDict[str, torch.nn.Parameter] = OrderedDict(
            zip(self.trainable_params_name, deepcopy(init_trainable_params))
        )

        # To make sure all algorithms run through the same client sampling stream.
        # Some algorithms' implicit operations at client side may disturb the stream if sampling happens at each FL round's beginning.
        
        self.client_sample_stream = [
            random.sample(
                self.train_clients, int(self.client_num_in_total * self.args.join_ratio)
            )
            for _ in range(self.args.global_epoch)
        ]
        
        
        # 生成一个包含0到49的列表

        

            
        # self.client_sample_stream = []
        # self.A = []
        # for i in range(10):
        #     clients = list(range(10))
        #     num_per_group = 3
        #     num_group = len(clients) // num_per_group
        #     chosen_client = i
        #     self.targe_client = chosen_client
        #     clients.remove(chosen_client)


        #     random.shuffle(clients)
        #     groups = []
        #     groups = [clients[i*num_per_group:(i+1)*num_per_group] for i in range(num_group)]
        #     groups.insert(0, [chosen_client])

        #     self.num_group = num_group + 1
            
        #     self.selected_group = [
        #         random.sample( 
        #             range(self.num_group),4
        #         )
        #         for _ in range(100)
        #     ]  
            
        #     first_element = 0  # 假设第一个元素是0,如果是其他值请修改
        #     self.selected_group = []
        #     for _ in range(100):    
        #         group = random.sample(range(1, self.num_group), 1)
        #         probability = 0.7
        #         if random.random() < probability:
        #             group.insert(0, first_element)
        #             groups.append(group)
        #         self.selected_group.append(group)


        #     for clients in self.selected_group:
        #         tmp = []
        #         a = [1 if i in clients else 0 for i in range(self.num_group)]
        #         self.A.append(a)
        #         for select_client in clients:
        #             tmp.extend(groups[select_client])
                    
        #         self.client_sample_stream.append(tmp)

   
 
        
        # self.client_sample_stream = [
        #     random.sample(
        #        range(50), 10
        #     )
        #     for _ in range(self.args.global_epoch)
        # ]
        


        # self.client_sample_stream = []
        # for i in range(10):
        #     self.client_sample_stream.append(random.sample(range(20), 8))
        # for i in range(self.client_num_in_total):
        #     cur = []
        #     next = []
        #     # for j in range(2,10):
        #     #     cur.append(j % self.client_num_in_total)
        #     # for j in range(3, 10):
        #     #     next.append(j % self.client_num_in_total)
        #     for j in range(i, i + 8):
        #         cur.append(j % self.client_num_in_total)
        #     for j in range(i + 1, i + 8):
        #         next.append(j % self.client_num_in_total)
        #     self.client_sample_stream.append(cur)
        #     self.client_sample_stream.append(next)
                

        self.selected_clients: List[int] = []
        self.current_epoch = 0

        # variables for logging
        if self.args.visible:
            self.viz = Visdom()
            self.viz_win_name = (
                    f"{self.algo}"
                    + f"_{self.args.dataset}"
                    + f"_{self.args.global_epoch}"
                    + f"_{self.args.local_epoch}"
            )
        self.clients_metrics = {i: {} for i in self.train_clients}
        self.clients_acc_stats = {i: {} for i in self.train_clients}
        self.logger = Console(record=self.args.log, log_path=False, log_time=False)
        self.test_results: Dict[int, Dict[str, str]] = {}
        self.train_progress_bar = (
            track(
                range(1000),
                # range(self.args.global_epoch),
                "[bold green]Training...",
                console=self.logger,
            )
            if not self.args.log
            else tqdm(range(self.args.global_epoch), "Training...")
        )

        # auxiliary data
        self.auxdata = []
        self.auxloader = None

        # 记录各个客户端在辅助数据集上的准确率
        self.acc_of_client = {key: {"acc_of_class": [], "test_correct": []} for key in range(self.client_num_in_total)}

        self.logger.log("=" * 20, "ALGORITHM:", self.algo, "=" * 20)
        self.logger.log("Experiment Arguments:", dict(self.args._get_kwargs()))



        # init trainer
        self.trainer = None
        # if default_trainer:
        #     self.trainer = FedAvgClient(deepcopy(self.model), self.args, self.logger)

        if self.args.dataset == 'cifar10':
            transform = Compose([  # 数据增强操作，训练集的预处理
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),  # 随机剪裁，大小为32*32，添加4个像素的填充内容
                transforms.RandomHorizontalFlip(),  # 随机垂直方向的翻转
                transforms.ToTensor(),
                transforms.Normalize(MEAN[self.args.dataset], STD[self.args.dataset])  # 归一化操作，数值是抽样得到的，无需考虑太
                # 多，分别是均值和标准差
            ])
            target_transform = None
        elif self.args.dataset == "fer2013" :
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                # transforms.RandomRotation(5),
                transforms.ToTensor(),
            ])
            target_transform = None
        elif self.args.dataset == "imdb" or self.args.dataset == "agnews":
            transform = None
            target_transform = None
        elif self.args.dataset == "food101":
            transform = None
            target_transform = None
        else:
            transform = Compose(
                [Normalize(MEAN[self.args.dataset], STD[self.args.dataset])]
            )
            # transform = None
            target_transform = None

        self.dataset = DATASETS[self.args.dataset](
            root=_PROJECT_DIR / "data" / self.args.dataset,
            args=self.args.dataset_args,
            transform=transform,
            target_transform=target_transform,
        )

        self.num_class = len(self.dataset.classes)

        self.class_datas = [[0 for i in range(self.num_class)] for j in range(self.num_class)]
        self.clients = []

        for i in range(self.client_num_in_total):
            if default_trainer:
                client = FedAvgClient(deepcopy(self.model), self.args, self.logger, i, self.dataset, data_indices)
                client.load_dataset()
                self.clients.append(client)

        # distribution of clients
        self.client_distribution = []
        self.client_test_rel = [{} for _ in range(self.client_num_in_total)]
        for i in range(self.client_num_in_total):
            self.client_distribution.append(self.clients[i].get_distribution(i))
            self.client_distribution[i] = [round(value, 4) for value in self.client_distribution[i]]
            self.client_test_rel[i]["distribution"] = self.client_distribution[i]
            self.client_test_rel[i]["acc"] = []
            self.client_test_rel[i]["logit"] = []


        if self.args.dataset_args['iid']:
            self.iid = True
        else:
            self.iid = False

        if self.args.dataset == "agnews":
            def collate_batch(batch):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                label_list, text_list, offsets = [], [], [0]
                for _text, _label in batch:
                    label_list.append(_label)
                    processed_text = _text.detach().clone().to(device)
                    text_list.append(processed_text)
                    offsets.append(processed_text.size(0))
                label_list = torch.tensor(label_list, dtype=torch.int64)
                offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
                text_list = torch.cat(text_list)
                return (text_list.to(device), offsets.to(device)), label_list.to(device)

            self.collate_batch = collate_batch
        else:
            def collate_batch(batch):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                data_list = []
                label_list = []
                for x, y in batch:
                    x, y = x.to(device), y.to(device)
                    data_list.append(x)
                    label_list.append(y)
                data_list = torch.stack(data_list)
                label_list = torch.tensor(label_list)
                return data_list.to(device), label_list.to(device)
            self.collate_batch = None
    
        if self.args.dataset == "agwnews" or self.args.dataset == "cifar10" :
            self.optimizer = Adam(
                trainable_params(self.model),
                self.args.local_lr,
                # self.args.momentum,
            )
        else:
            self.optimizer = SGD(
                trainable_params(self.model),
                self.args.local_lr,
                self.args.momentum,
                self.args.weight_decay,
            )
        # self.optimizer = SGD(self.model.parameters(), 1e-3)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
    
    
    def train(self):
        
        A = []
        B = []
        rel = []
        # clients_delta = [None] * self.client_num_in_total
        # pre_delta_list = [None] * self.client_num_in_total
        clients_delta = [None] * self.client_num_in_total
        
        clients_distance = [[] for _ in range(self.client_num_in_total)]
        for E in self.train_progress_bar:
        # E = 0

        # target_client = 0
        # while E > -1:
             
            self.current_epoch = E
            if (E + 1) % self.args.verbose_gap == 0:
                self.logger.log("-" * 26, f"TRAINING EPOCH: {E + 1}", "-" * 26)
 
            self.selected_clients = self.client_sample_stream[E]

            # if (E + 1) % self.args.test_gap == 0:
            #     self.test()
            
            shadow_delta = []
            for i in range(self.num_class):
                shadow_delta.append(self.shadow_train(self.load_shadow_data(self.class_datas[i][:30])))
            delta_list = []
            for delta in shadow_delta:
                for name, param in delta.items() :
                    if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    # if 'classifier' in name:
                        delta_list.append(param.detach().cpu().numpy())
                
            # shadow_delta = []
            # for i in range(self.num_class):
            #     shadow_delta.append(self.shadow_train(self.load_shadow_data(self.class_datas[i][:100])))
                

            # for j in  range(240):
            #     for i in range(self.num_class):
            #         plt.plot(range(20), delta_list[i][0][j*20:(j+1)*20], label=str(i))
            #     plt.legend()
            #     plt.show()
            #     plt.savefig('1.pdf')
            #     plt.clf()
                

            delta_cache = []
            weight_cache = []

            for client_id in self.selected_clients:

                delta, weight, self.clients_metrics[client_id][E] = self.clients[client_id].train(
                    client_id=client_id,
                    new_parameters=deepcopy(self.global_params_dict),
                    verbose=((E + 1) % self.args.verbose_gap) == 0,
                )
                delta_cache.append(delta)
                weight_cache.append(weight)    

            # if E > 1:
            #     for client_id, delta in zip(self.selected_clients, delta_cache):
            #         pre_delta = clients_delta[client_id]
            #         distance = self.cadulate_distance(pre_delta, delta)
            #         print(distance)

            next_global_params_dict, global_delta = self.aggregate(delta_cache, weight_cache)
            # self.global_params_dict = next_global_params_dict
            
            if E  % 1 == 0:
                print("Epoch: ", E)
                deltas = []
                for i in range(len(self.selected_clients)):
                    print("client_id: ", i)
                    index = self.selected_clients.index(i)
                    deltas.append(delta_cache[index])

                self.attack_test(delta_list, deltas)

                
                self.ccs(shadow_delta, deltas)
                
                self.decaf(deltas)
                print("hh")
            # self.global_params_dict = next_global_params_dict

            
            # if E == 10:
            #     torch.save(self.model.state_dict(), 'model.pth')
            
            
            
            # if E > 0:
            #     for client_id, pre_delta in enumerate(pre_delta_list):       
            #         delta = delta_cache[self.selected_clients.index(client_id)]
            #         cos_distance = F.cosine_similarity(self.flatten(pre_delta), self.flatten(delta), dim=0).item()
            #         L1_distance = torch.norm(self.flatten(pre_delta) - self.flatten(delta), p=1).item()
            #         L1_norm = torch.norm(self.flatten(delta), p=1).item()
            #         print("client_id: ", client_id, "cos_distance: ", cos_distance, "L1_distance: ", L1_distance)
            #         distance = {"cos_distance": cos_distance, "L1_distance": L1_distance, "L1_norm": L1_norm}
            #         clients_distance[client_id].append(distance)
            
            
            # if E == 0:
            #     for client_id, delta in zip(self.selected_clients, delta_cache):
            #         pre_delta_list[client_id] = delta
            
        
            
            # 被动
            # if E >= 1:
                       
            #     participated_client = [0 for _ in range(self.client_num_in_total)]
            #     # participated_client = [0 for _ in range(6)]
            #     for client_id, delta in zip(self.selected_clients, delta_cache):
            #         participated_client[client_id] = 1   
            #         clients_delta[client_id] = delta
                    
            #     pre_rank = self.get_rank(A)
            #     next_A = list(A)
            #     next_A.append(participated_client)
            #     rank = self.get_rank(next_A)
            #     print(f"rank: {rank}")
                
            #     if rank > pre_rank:
            #         A = next_A
            #         # b = torch.cat((global_delta[12].flatten(), global_delta[13].flatten()), dim=0).tolist()
            #         # b = global_delta[60].flatten().tolist()
            #         if self.args.dataset == "food101":
            #             weight = global_delta[60].flatten()
            #             bias   = global_delta[61].flatten()
            #             b = torch.cat((weight, bias), dim=0).tolist()
            #         elif self.args.dataset == "agnews":
            #             weight = global_delta[1].flatten()
            #             bias   = global_delta[2].flatten()
            #             b = torch.cat((weight, bias), dim=0).tolist()
            #         else:
            #             # 拼接多个层的参数作为 b
            #             weight = global_delta[12].flatten()
            #             bias   = global_delta[13].flatten()
            #             b = torch.cat((weight, bias), dim=0).tolist()

            #         B.append(b)
                    
            #     if rank == self.client_num_in_total:
            #         print("it can be solved")
                    
            #         tensor_A = torch.tensor(A).float().to(self.device)
            #         tensor_B = torch.tensor(B).float().to(self.device)
            #         X = torch.linalg.solve(tensor_A, tensor_B)
                    

                    
            #         # for client_id, delta in enumerate(clients_delta):
            #         #     client_delta = self.flatten(delta).to(self.device)
                        
            #         #     cos_distance = F.cosine_similarity(client_delta, X[client_id], dim=0).item()
            #         #     L2_distance = torch.norm(client_delta - X[client_id], p=1).item() 
            #         #     print("client_id: ", client_id, "cos_distance: ", cos_distance, "L2_distance: ", L2_distance)
                    
            #         # print("breakpoint")
                    
            #         # A_bias = torch.cat([tensor_A, torch.ones(20, 1).to(self.device)], dim=1)
            #         # X_solve = torch.linalg.solve(A_bias.T @ A_bias, A_bias.T @ tensor_B)

                    
            #         X = X.cpu().detach().numpy()
                    
            #         ndarray_A = np.array(A)
            #         ndarray_B = np.array(B)                    
            #         m, n = ndarray_A.shape
            #         _, k = ndarray_B.shape

            #         lstsq_x, _, _, _ = np.linalg.lstsq(ndarray_A, ndarray_B, rcond=None)
                    
            #         if self.args.dataset == "food101":

            #         # 原始层的形状
            #             w_shape = global_delta[60].shape
            #             b_shape = global_delta[61].shape

            #             # 拆分解向量
            #             len_w = global_delta[60].numel()
            #             len_b = global_delta[61].numel()
            #             solved_g = []
            #             for w in lstsq_x:
                            
            #                 solved_w = w[:len_w].reshape(w_shape)
            #                 solved_b =w[len_w:len_w+len_b].reshape(b_shape)

            #             # 恢复为 dict
            #                 restored_dict = {}
            #                 restored_dict["classifier.weight"] = torch.tensor(solved_w).to(self.device)
            #                 restored_dict["classifier.bias"] = torch.tensor(solved_b).to(self.device)
            #                 solved_g.append(restored_dict)
            #         elif self.args.dataset == "mnist" or self.args.dataset == "fmnist":
            #             w_shape = global_delta[12].shape
            #             b_shape = global_delta[13].shape

            #             len_w = global_delta[12].numel()
            #             len_b = global_delta[13].numel()
            #             solved_g = []
            #             for w in lstsq_x:
                            
            #                 solved_w = w[:len_w].reshape(w_shape)
            #                 solved_b =w[len_w:len_w+len_b].reshape(b_shape)

            #                 restored_dict = {}
            #                 restored_dict["classifier.weight"] = torch.tensor(solved_w).to(self.device)
            #                 restored_dict["classifier.bias"] = torch.tensor(solved_b).to(self.device)
            #                 solved_g.append(restored_dict)
            #         elif self.args.dataset == "agnews":
            #             w_shape = global_delta[1].shape
            #             b_shape = global_delta[2].shape

            #             len_w = global_delta[1].numel()
            #             len_b = global_delta[2].numel()
            #             solved_g = []
            #             for w in lstsq_x:
                            
            #                 solved_w = w[:len_w].reshape(w_shape)
            #                 solved_b =w[len_w:len_w+len_b].reshape(b_shape)

            #                 restored_dict = {}
            #                 restored_dict["classifier.weight"] = torch.tensor(solved_w).to(self.device)
            #                 restored_dict["classifier.bias"] = torch.tensor(solved_b).to(self.device)
            #                 solved_g.append(restored_dict)
                    
            #         tensor_lstsq_x = torch.tensor(lstsq_x).to(self.device)
                    
                    # for client_id, delta in enumerate(clients_delta):
                    #     client_delta = self.flatten(delta).to(self.device)
                        
                    #     cos_distance = F.cosine_similarity(client_delta, tensor_lstsq_x[client_id], dim=0).item()
                    #     L2_distance = torch.norm(client_delta - tensor_lstsq_x[client_id], p=1).item() 
                    #     print("client_id: ", client_id, "cos_distance: ", cos_distance, "L2_distance: ", L2_distance)
                    
                    # print("breakpoint")

                    
                    # 初始化 X 为零矩阵 (n x k)
                    # np_X = np.zeros((n, k))
                    
                    # # 迭代过程
                    # max_iter = 3000 
                    # eta = 1e-2
                    # for i in range(max_iter):
                    #     # 计算梯度，对每一列分别更新
                    #     gradient = ndarray_A.T @ (ndarray_A @ np_X - ndarray_B)
                        
                    #     # 更新 X
                    #     np_X = np_X - eta * gradient
                        
                    #     # 计算损失函数值（为了判断是否收敛）
                    #     loss = np.linalg.norm(ndarray_A @ np_X - ndarray_B)**2 / 2
                        
                    #     if i % 100 == 0:
                    #         print(f"Iteration {i}, Loss: {loss}")
                        
                    #     # 如果损失足够小，停止迭代
                    #     if loss < 1e-9:
                    #         print(f"收敛于迭代次数 {i+1}")
                    #         break
                            
                    # tensor_X = torch.tensor(np_X).to(self.device)
                    # for client_id, delta in enumerate(clients_delta):
                    #     client_delta = self.flatten(delta).to(self.device)
                        
                    #     cos_distance = F.cosine_similarity(client_delta, tensor_X[client_id], dim=0).item()
                    #     L2_distance = torch.norm(client_delta - tensor_X[client_id], p=1).item()
                    #     print("client_id: ", client_id, "cos_distance: ", cos_distance, "L2_distance: ", L2_distance)
                    # print("breakpoint")

                    
                    # self.attack_test(delta_list, np_X)
            #         self.attack_test(delta_list, solved_g)
            #         self.ccs(shadow_delta, solved_g)
            #         self.decaf(solved_g)
            #         A.pop(0)
            #         B.pop(0)
                    
            # else :
            
            #     self.global_params_dict = next_global_params_dict



  

                    
            # 主动
            # tmp = {}
            # target_client =  0
            # if target_client in self.selected_clients:
            #     target_delta = self.flatten(delta_cache[self.selected_clients.index (target_client)])
                        
            # pre_rank = self.get_rank(A)
            # next_A = list(A)
            # next_A.append(self.A[E])
            # rank = self.get_rank(next_A)
            # if rank > pre_rank:
            #     A = next_A
            #     B.append(global_delta[60].flatten().tolist())
            # if rank == self.num_group:
            #     tensor_A = torch.tensor(A).float().to(self.device)
            #     tensor_B = torch.tensor(B).float().to(self.device)
            #     X = torch.linalg.solve(tensor_A, tensor_B)
                
            #     ndarray_A = np.array(A)
            #     ndarray_B = np.array(B)
            #     ndarray_X = np.linalg.solve(ndarray_A,ndarray_B)
            #     np_target_delta = target_delta.tolist()
                
            #     cos = F.cosine_similarity(target_delta, torch.tensor(ndarray_X)[0].to(self.device), dim=0).item()
            #     tmp["11"] = cos
            #     cos_distance = F.cosine_similarity(target_delta, X[0], dim=0).item()
            #     print("cos_distance: ", cos_distance)
            #     print("jj")
                
            #     m, n = ndarray_A.shape
            #     _, k = ndarray_B.shape
                
            #     # 初始化 X 为零矩阵 (n x k)
            #     X = np.zeros((n, k))
                
            #     # 迭代过程
            #     max_iter = 2000 
            #     eta = 0.01
            #     for i in range(max_iter):
            #         # 计算梯度，对每一列分别更新
            #         gradient = ndarray_A.T @ (ndarray_A @ X - ndarray_B)
                    
            #         # 更新 X
            #         X = X - eta * gradient
                    
            #         # 计算损失函数值（为了判断是否收敛）
            #         loss = np.linalg.norm(ndarray_A @ X - ndarray_B)**2 / 2
                    
            #         # 如果损失足够小，停止迭代
            #         if loss < 1e-7:
            #             print(f"收敛于迭代次数 {i+1}")
            #             break
            #     cos = F.cosine_similarity(target_delta, torch.tensor(X)[0].to(self.device), dim=0).item()
            #     tmp["22"] = cos
            #     rel.append(tmp)
            #     print(cos)
            #     print('xx')
            #     nnls_rel, predis, tmp = self.new_way(delta_list, X[0])
            #     target_dis = self.client_distribution[target_client]
           
                
                
            #     constructed_weight = sum(self.flatten(t) * w for t, w in zip(shadow_delta, torch.tensor(nnls_rel)))
                
            #     cos  = F.cosine_similarity(target_delta, constructed_weight, dim=0).item()
            #     target_client += 1
            #     A = []
            #     B = []
            #     E = len(rel) * 100
            #     tmp = {}
            #     # del A[0]
            #     # del B[0]
            # E = E + 1
            # # self.global_params_dict = next_global_params_dict
            


    def test(self):
        loss_before, loss_after = [], []
        correct_before, correct_after = [], []
        num_samples = []
        for client_id in self.test_clients:
            client_local_params = self.generate_client_params(client_id)
            stats = self.clients[client_id].test(client_id, client_local_params)

            correct_before.append(stats["before"]["test"]["correct"])
            correct_after.append(stats["after"]["test"]["correct"])
            loss_before.append(stats["before"]["test"]["loss"])
            loss_after.append(stats["after"]["test"]["loss"])
            num_samples.append(stats["before"]["test"]["size"])

        loss_before = torch.tensor(loss_before)
        loss_after = torch.tensor(loss_after)
        correct_before = torch.tensor(correct_before)
        correct_after = torch.tensor(correct_after)
        num_samples = torch.tensor(num_samples)

        self.test_results[self.current_epoch + 1] = {
            "loss": "{:.4f} -> {:.4f}".format(
                loss_before.sum() / num_samples.sum(),
                loss_after.sum() / num_samples.sum(),
            ),
            "accuracy": "{:.2f}% -> {:.2f}%".format(
                correct_before.sum() / num_samples.sum() * 100,
                correct_after.sum() / num_samples.sum() * 100,
            ),
        }

    @torch.no_grad()
    def update_client_params(self, client_params_cache: List[List[torch.nn.Parameter]]):
        if self.unique_model:
            for i, client_id in enumerate(self.selected_clients):
                self.client_trainable_params[client_id] = [
                    param.detach().to(self.device) for param in client_params_cache[i]
                ]
        else:
            raise RuntimeError(
                "FL system don't preserve params for each client (unique_model = False)."
            )

    def generate_client_params(self, client_id: int) -> Dict[str, torch.Tensor]:
        if self.unique_model:
            return OrderedDict(
                zip(self.trainable_params_name, self.client_trainable_params[client_id])
            )
        else:
            return self.global_params_dict

    @torch.no_grad()
    def aggregate(self, delta_cache: List[List[torch.Tensor]], weight_cache: List[int]):

        next_global_params_dict = deepcopy(self.global_params_dict)

        # weights = torch.tensor(weight_cache, device=self.device) / sum(weight_cache)
        # delta_list = [list(delta.values()) for delta in delta_cache]
        # aggregated_delta = [
        #     torch.sum(weights * torch.stack(diff, dim=-1), dim=-1)
        #     for diff in zip(*delta_list)
        # ]
        
        weights = torch.tensor(1/len(delta_cache), device=self.device)
        delta_list = [list(delta.values()) for delta in delta_cache]
        aggregated_delta = [
            torch.sum(weights * torch.stack(diff, dim=-1), dim=-1)
            for diff in zip(*delta_list)
        ]

        for param, diff in zip(next_global_params_dict.values(), aggregated_delta):
            param.data -= diff.to(self.device)

        return next_global_params_dict, aggregated_delta


    def check_convergence(self):
        train_correct_before = [
            [
                self.clients_metrics[cid][epoch]["before"]["train"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        train_correct_after = [
            [
                self.clients_metrics[cid][epoch]["after"]["train"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        train_num_samples = [
            [
                self.clients_metrics[cid][epoch]["before"]["train"]["size"]
                for cid in clients 
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        test_correct_before = [
            [
                self.clients_metrics[cid][epoch]["before"]["test"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        test_correct_after = [
            [
                self.clients_metrics[cid][epoch]["after"]["test"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        test_num_samples = [
            [
                self.clients_metrics[cid][epoch]["before"]["test"]["size"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]

        self.logger.log("Convergence on train data:")
        self.logger.log("Accuracy (before):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(train_correct_before, train_num_samples)):
            acc_before = sum(corr) / (sum(n) * 100.0)
            for i, acc in enumerate(acc_range):
                if acc_before >= acc and acc_before > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_before, E
                        )
                    )
                    max_acc = acc_before
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]

        self.logger.log("\nAccuracy (after):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(train_correct_after, train_num_samples)):
            acc_after = sum(corr) / sum(n) * 100.0
            for i, acc in enumerate(acc_range):
                if acc_after >= acc and acc_after > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_after, E
                        )
                    )
                    max_acc = acc_after
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]

        self.logger.log("\nConvergence on test data:")
        self.logger.log("Accuracy (before):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(test_correct_before, test_num_samples)):
            acc_before = sum(corr) / sum(n) * 100.0
            for i, acc in enumerate(acc_range):
                if acc_before >= acc and acc_before > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_before, E
                        )
                    )
                    max_acc = acc_before
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]

        self.logger.log("\nAccuracy (after):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(test_correct_after, test_num_samples)):
            acc_after = sum(corr) / sum(n) * 100.0
            for i, acc in enumerate(acc_range):
                if acc_after >= acc and acc_after > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_after, E
                        )
                    )
                    max_acc = acc_after
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]


    def load_auxiliary_dataset(self):
        ori_dataset = self.dataset
        print(ori_dataset.classes)
        num_classes = len(ori_dataset.classes)

        targets_numpy = self.dataset.targets
        total_num = len(targets_numpy)
        start_index = int(total_num * 0.1)
        class_samples = [[] for _ in range(self.num_class)]
        for i in range(start_index, total_num):
            class_samples[targets_numpy[i]].append(i)


        # class_samples = [np.where(targets_numpy == (i+1))[0] for i in range(num_classes)]
        self.class_datas = class_samples

    def load_shadow_data(self, data_indices: List):

        dataset = Subset(self.dataset, indices=data_indices)
        return DataLoader(dataset, batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=True)



    def get_origin_model(self, delta):
        model_params_dict = deepcopy(self.global_params_dict)
        delta_list = list(delta.values())
        for param, diff in zip(model_params_dict.values(), delta_list):
            param.data -= diff.to(self.device)
        return model_params_dict


    def test_client_acc(self, model_params):

        testset = []
        for i in range(len(self.class_datas)):
            testset.extend(self.class_datas[i][:200])
        testdata = DataLoader(Subset(self.dataset, indices=testset), batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=False)

        rel = self.model_test(model_params, testdata)

        return rel
    
    def gradient_descent(self, A, y, learning_rate=0.01, max_iters=1000, tol=1e-6):
    # 初始化x为零向量
        x = np.ones(self.num_class)
        for _ in range(max_iters):
            # 计算残差和梯度
            residual = A.dot(x) - y
            gradient = 2 * A.T.dot(residual)
            # 检查收敛条件
            if np.linalg.norm(gradient) < tol:
                break
            # 更新x
            x -= learning_rate * gradient
        return x
    
    
    def decaf(self, list):
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        
        delta_list = [] 
        for param in list:
            for name, p in param.items():
                if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    delta_list.append(torch.flatten(p.detach().cpu()).numpy())
            
        for i in range(len(self.selected_clients)):
            # client_id = self.selected_clients[i]
            client_id = i
            delta = delta_list[client_id]
            null_class = self.class_remove(delta)
            shadow_delta = self.gradient_base_construction(null_class)
            dis = self.cleas_decomposition(shadow_delta, delta)
            pred_dis = []
            m = 0
            sum_vale = sum(dis) - dis[-1]
            for j in range(self.num_class):
                if j in null_class:
                    pred_dis.append(0)
                else :
                    pred_dis.append((dis[m]+dis[-1]) / (sum_vale+dis[-1]*(len(dis)-1)))
                    m += 1
            predicted_dis[client_id] = pred_dis
            
        self.show_performance("decaf", predicted_dis)
        
        
            
        
        
        return predicted_dis
    
    def cleas_decomposition(self, shadow_delta, target_delta):

        weight = np.full(len(shadow_delta), 0.5).T
        max_value = max(target_delta)
        order_of_magnitude = int(torch.floor(torch.log10(torch.tensor(max_value))).item())
        # target_magnitude = 1e-1 / pow(10, order_of_magnitude)
        # target_delta = np.array(target_delta).T *target_magnitude
        # shadow_delta = np.array(shadow_delta).T * target_magnitude 
        if self.args.dataset == "agnews":
            magnitude = 10
        elif self.args.dataset == "gtsrb" or self.args.dataset == "cifar10":
            magnitude = 10
        elif self.args.dataset == "food101":
            magnitude = 100
        else :
            magnitude = 100
        
        target_delta = np.array(target_delta).T * magnitude
        shadow_delta = np.array(shadow_delta).T * magnitude
        epoch = 1000
        learning_rate = 1e-2

        for i in range(epoch):
        # 预测值：shadow_delta (840x11) @ weights (11x1) = 840x1
            pred = shadow_delta @ weight
            
            # 计算误差：840x1
            error = pred - target_delta
            
            # 计算均方误差损失
            loss = np.mean(error ** 2)

            
            # 计算梯度：链式法则得到梯度是 shadow_delta.T @ error (11x1)
            gradient = shadow_delta.T @ error
            
            # 更新权重
            weight -= learning_rate * gradient
            weight = np.maximum(weight, 0)
            
            # 可选：打印损失（每隔一定次数）
            # if i % 100 == 0:
            #     print(f"Iteration {i}, Loss: {loss:.6f}")
            # if loss < 1e-4:
            #     break
            if i > 500:
                learning_rate = 1e-3
            
        return weight
    
    def gradient_base_construction(self, null_class):
        
        shadow_delta = []
        global_index = []
        for j in range(self.num_class):
            if j not in null_class:
                tmp = self.class_datas[j][:200]
                gradient = self.shadow_train(self.load_shadow_data(tmp))
                for name, p in gradient.items():
                    if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                        shadow_delta.append(torch.flatten(p.detach().cpu()).numpy())
                global_index.extend(tmp)
        
        gradient = self.shadow_train(self.load_shadow_data(global_index))
        for name, p in gradient.items():
            if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                shadow_delta.append(torch.flatten(p.detach().cpu()).numpy())
        
        return shadow_delta
        
    
    def class_remove(self, delta):
        null_class = []
        param_num = len(delta)//self.num_class
        for i in range(self.num_class):
            flag = False
            for j in range(param_num):
                if delta[i*param_num + j] < 0:
                    flag = True
                    break
            if flag == False:
                null_class.append(i)
        return null_class


    def ccs(self, delta_list, deltas):
        
        # shadow_delta = []

        # for i in range(self.num_class):

        #     self.shadow_weights[i] = self.shadow_train(self.shadowLoader[i])

        #     delta = OrderedDict()
        #     for (name, p0), p1 in zip(
        #             self.global_params_dict.items(), trainable_params(self.shadow_weights[i])
        #     ):
        #         delta[name] = p0.to(self.device) - p1

        shadow_delta = delta_list
        
        num = len(self.selected_clients)
        B = []
        for param in shadow_delta:
            if self.args.dataset == "cifar10":
                B.append(param["classifier.bias"].cpu().detach().tolist())
            elif self.args.dataset == "fer2013":
                B.append(param["classifier.bias"].cpu().detach().tolist())
            elif self.args.dataset == "food101":
                B.append(param["fc.bias"].cpu().detach().tolist())
            else:
                B.append(param["classifier.bias"].cpu().detach().tolist())
            


        B = np.array(B, dtype=np.float32)
        B = B.T
        # B = torch.from_numpy(B)*100
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        for i in range(num):
            client_id = self.selected_clients[i]
            client_id = i
            if self.args.dataset == "cifar10":
                b = deltas[i]["classifier.bias"]
            elif self.args.dataset == "fer2013":
                b = deltas[i]["classifier.bias"]
            elif self.args.dataset == "food101":
                b = deltas[i]["fc.bias"]
            else:
                b = deltas[i]["classifier.bias"]
                

            b = np.array(b.cpu().detach().tolist(), dtype=np.float32)

            # B = torch.tensor(B, dtype=torch.float32)
            # b = torch.tensor(b, dtype=torch.float32)
            # try:
            #     pre, tmp = nnls(B, b)
            # except Exception as e:
            #     print(f"An error occurred: {e}")
            #     continue
            
            pre, residuals, rank, s = np.linalg.lstsq(B, b, rcond=None)
            min_value = min(pre)
            max_value = max(pre)
            # pre, _ = nnls(B, b)
            pre = [(x - min_value) / (max_value - min_value) if max_value != min_value else 0 for x in pre]
   
            # b = torch.from_numpy(b)*100


            # 初始化 x，设置为可优化参数
            # x = torch.randn(B.shape[1], requires_grad=True)
            # optimizer = torch.optim.SGD([x], lr=1e-3)

            # for epoch in range(100):
            #     optimizer.zero_grad()

            #     # 约束 x 为非负
            #     x_proj = torch.clamp(x, min=0)

            #     # 计算损失并反向传播
            #     loss = F.mse_loss(B @ x_proj, b)
            #     loss.backward()
            #     optimizer.step()

            #     # 再次投影，确保 x 非负
            #     with torch.no_grad():
            #         x.clamp_(min=0)

            #     # if epoch % 100 == 0:
            #     #     print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

            # # 最终结果
            # pre = x.detach().numpy()
            
            

            total = sum(pre)
            pre = [x / total for x in pre]
            predicted_dis[client_id] = list(pre)
            client_dis = self.client_distribution[client_id]
            # self.ccs_pre[client_id] = [a + b for a, b in zip(self.ccs_pre[client_id], pre)]
            # self.ccs_pre[client_id] = pre
            
        self.show_performance("ccs", predicted_dis)
        return predicted_dis
    
    def show_performance(self, fun_name, predicted_dis):
        kl_distances = []
        L1_distances = []
        cos_distances = []
        wass_distances = []
        js_distances = []
    

        result = []
        for i in range(len(self.selected_clients)):


            total = sum(predicted_dis[i])
            if (total == 0):
                continue

            # print("predicted dis:")
            # print(formatted_output)

            # print("real dis")
            # formatted_output = ", ".join([f"{x:.{4}f}" for x in self.client_distribution[i]])
            # print(formatted_output)


            predicted = predicted_dis[i]
            real = self.client_distribution[i]
        
            real = np.array(real)
            predicted = np.array(predicted) 
            
            L1 = np.linalg.norm(predicted - real, ord=1)
            L1_distances.append(L1)

            cos = F.cosine_similarity(torch.from_numpy(predicted), torch.from_numpy(real), dim=0).item()
            cos_distances.append(1-cos)

            real = np.array(real) + 1e-4
            predicted = np.array(predicted) + 1e-4
            kl = stats.entropy(real, predicted)
            kl_distances.append(kl)
            
            
            dis = [j for j in range(self.num_class)]
            wasserstein = wasserstein_distance(dis, dis, real, predicted)
            wass_distances.append(wasserstein)
            
            M = (predicted + real) / 2
            js = 0.5 * entropy(predicted, M) + 0.5 * entropy(real, M)
            js_distances.append(js)

            # formatted_output = ", ".join(
            #         [f"{x:.{4}f}" for x in tmp])
            # self.logger.log(
            #     "init: " + formatted_output + "  hhh"
            # )
            
            # formatted_output = ", ".join(
            #         [f"{x:.{4}f}" for x in real])
            # self.logger.log(
            #     "real: " + formatted_output
            # )
            # print(" ")
        self.logger.log(fun_name + ": ")
        self.logger.log("average of wass distance: {}".format(sum(wass_distances)/self.client_num_in_total))
        self.logger.log("average of kl distance: {}".format(sum(kl_distances)/self.client_num_in_total))
        self.logger.log("average js distance: {}".format(sum(js_distances)/self.client_num_in_total))
        self.logger.log("average of L1 distance: {}".format(sum(L1_distances)/self.client_num_in_total))
        # self.logger.log("average of cos distance: {}".format(sum(cos_distances)/self.client_num_in_total))

    
    def new_way(self, shadow_list, target_delta):
        delta_list = shadow_list
        # for delta in shadow_list:
        #     for name, param in delta.items():
        #         if 'classifier.weight' in name:
        #             delta_list.append(param.detach().cpu().numpy())
        
        for name, param in target_delta.items():
            if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                target_delta = param.detach().cpu().numpy()
        
        
        target_delta = target_delta.reshape(self.num_class,-1)
    
        init_weight = []
        for i in range(self.num_class):
            temp = []
            for k, (numerator, denominator) in enumerate(zip(target_delta[i], delta_list[i][i])):
                client_values = [delta_list[j][i][k] for j in range(self.num_class) if j != i]
                
                max_value = max(client_values)
                 
                if numerator < 0 and denominator < 0 and max_value!= 0 and abs(denominator)/max_value > 10:
                    temp.append(numerator / denominator) 
            if len(temp) > 0:
                init_weight.append(sum(temp) / len(temp))
            else:
                init_weight.append(0)
            plt.plot(range(20), delta_list[i][0][0:20], label=str(i))

        plt.plot(range(20), target_delta[0][0:20], label=f"target",linestyle='--')
        plt.legend()
        plt.show()
        plt.savefig('1.pdf')
        plt.clf()
        
        # init_weight = [value / sum(init_weight) for value in init_weight]
        # num_per_class = [math.floor(1000*value) for value in init_weight]
        
        # train_delta = []
        # for i in range(10):
        #     num = num_per_class[i]
        #     if num != 0:
        #         train_delta.append(self.shadow_train(self.load_shadow_data(self.class_datas[i][:num])))
        #     else :
        #         zeroed_ordered_dict = OrderedDict((key, torch.zeros_like(value)) for key, value in shadow_list[0].items())
        #         train_delta.append(zeroed_ordered_dict)
        # delta_list = []
        # for delta in train_delta:
        #     for name, param in delta.items():
        #         if 'classifier.weight' in name:
        #             delta_list.append(param.detach().cpu().numpy())  
                    
        # global_data = []
        # for i in range(10):
        #     global_data.extend(self.class_datas[i][:200])
        
        # global_weight = self.shadow_train(self.load_shadow_data(global_data))
        # for name, param in delta.items():
        #     if 'classifier.weight' in name:
        #         gobal_delta = param.detach().cpu().numpy()
            
        
        equations = []
        y = []
        
        input_dim = len(delta_list[0][0])
        for i in range(input_dim):
            for j in range(self.num_class):
                w = []
                for k in range(self.num_class):
                    w.append(delta_list[k][j][i])
        
                abs_value = np.abs(w)
                sorted_array = np.sort(abs_value)
                max_value = sorted_array[-1]
                max_index = np.where(abs_value == max_value)
                max_index = max_index[0][0]
                second_max_value = sorted_array[-2]
                # if second_max_value / max_value < 0.3 :
                # if max_value > 1e-4:
                # if target_delta[j][i] != 0 and max_value != 0:
                equations.append(w)
                # w.append(target_delta[j][i])
                y.append(target_delta[j][i])
        
        # equations = np.array(equations)
        
        # row_sums = equations.sum(axis=1)
        # filtered_arr = equations[row_sums != 0]

        # # 2. 计算每行均值（保持二维）
        # row_means = filtered_arr.mean(axis=1, keepdims=True)

        # # 3. 每行除以均值
        # normalized_arr = filtered_arr / row_means
        
        # y = normalized_arr[:, -1]
        # equations = normalized_arr[:, :-1]
    
        length = len(equations)
        ans = []
        
        # gd_rel = self.gradient_descent(np.array(equations)*100, np.array(y)*100).tolist()
        
        
        # for i in range(length):
        #     tmp_list = [abs(value) for value in equations[i] if value != 0]
        #     if len(tmp_list) == 0:
        #         continue
        #     min_value = min(tmp_list)

        #     infaltion = min_value / 1e-5
        #     equations[i] = [equations[i][j] / infaltion for j in range(len(equations[i]))]
        #     y[i] = y[i] / infaltion
            
        

        V = torch.from_numpy(np.array(equations))
        y = torch.from_numpy(np.array(y))
        V = V.to(torch.float32)
        y = y.to(torch.float32)
        
        
        nnls_tmp, norm = nnls(V, y)
        rel = nnls_tmp.tolist()
        sum_rel = sum(rel)
        nnls_rel = [value / sum_rel for value in rel]
        # actual_value = [w*num for w, num in zip(rel, num_per_class)]
        # nnls_rel = [val / sum(actual_value) for val in actual_value]
    

        # print(nnls_rel)
        #return rel
        
        # V_unit = V / V.norm(p=2, dim=1, keepdim=True)  # 按行单位化
        # y_unit = y / y.norm(p=2)  # 对 y 进行单位化
        # weights = torch.nn.Parameter(torch.full((10,), 1, dtype=torch.float32,requires_grad=True))  # 每个权重初始值为 0.5
        
        weights = torch.nn.Parameter(torch.tensor(init_weight, dtype=torch.float32), requires_grad=True)
            
        
        # global_ratio = torch.tensor(0.1, dtype=torch.float32, requires_grad=True)
        # global_vec = torch.from_numpy(gobal_delta).flatten()
        # 定义均方误差损失函数
        # loss_fn = nn.CosineEmbeddingLoss()
        # loss_fn = CombinedLoss(alpha=0.2, beta=1.0)
        # 使用 SGD 优化器
        loss_fn = nn.MSELoss()
        # optimizer = SGD([weights, global_ratio], lr=0.001) 
        optimizer = SGD([weights], lr=0.01) 
        # optimizer = torch.optim.Adam([weights], lr=0.001)

        num_epochs = 2000  # 最大迭代次数
        tol = 1e-7         # 收敛容忍度

        for epoch in range(num_epochs):
            # normalized_weights = torch.nn.functional.softmax(weights, dim=0)
            y_pred = V @ weights
            # y_pred = V @ weights + global_ratio * global_vec
            # loss = loss_fn(y_pred, y, torch.tensor(1))
            loss = loss_fn(y_pred, y)
            # delta = 1e-4  # 需调整
            # error = V @ weights - y
            # loss = torch.mean(torch.where(torch.abs(error) <= delta, 
            #                   0.5 * error**2, 
            #                   delta * torch.abs(error) - 0.5 * delta**2))
            # loss = torch.mean((V @ weights - y)**2)
            loss.backward()
            optimizer.step()
            

             
            with torch.no_grad():
                weights.clamp_(0, None)
                # global_ratio.clamp_(0, 1)
                 
            # if epoch % 100 == 0 or loss.item() < tol:
            #     print(f"Epoch {epoch}, Loss: {loss.item()}")
            if loss.item() < tol:
                # print(f"Converged at epoch {epoch}")
                break

        dis = weights.detach().numpy().tolist()
        sum_rel = sum(dis)
        dis = [value / sum_rel for value in dis]

        
        # actual_value = [w*num for w, num in zip(dis, num_per_class)]
        # dis = [val / sum(actual_value) for val in actual_value]
        
    
        
    
        
        return nnls_rel, dis, nnls_tmp
    
    def attack_test(self,shadow_delta, predited_delta):

        rel = {}
        rel["pre_result"] = []
        rel["real_distribution"] = []
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        for client_id, delta in enumerate(predited_delta):
        # for client_id, delta in zip(self.selected_clients, predited_delta):
            # nnls_dis, predicted, sgd_rel = self.new_way(shadow_delta, delta) 
            predicted, nnls_dis, hhh = self.new_way(shadow_delta, delta)
            true_dis = self.client_distribution[client_id]
            predicted_dis[client_id] = predicted
            
            # class_delta = []
            # for i in range(self.num_class):
            #     sample_num = math.floor(predicted[i] * 500)
            #     if sample_num == 0:
            #         class_delta.append(OrderedDict((key, torch.zeros_like(value)) for key, value in self.global_params_dict.items()))
            #     else:
            #         class_delta.append(self.shadow_train(self.load_shadow_data(self.class_datas[i][:sample_num])))
            # delta_list = []
            # for tmp in class_delta:
            #     for name, param in tmp.items():
            #         if 'classifier.weight' in name:
            #             delta_list.append(param.detach().cpu().numpy())
                        
            # cur_predicted, nnls_dis, hhh = self.new_way(delta_list, delta)
            # cur_predicted = [value1 * value2 for value1, value2 in zip(hhh, predicted)]
            
            # sum_val = sum(cur_predicted)
            # cur_predicted = [value / sum_val for value in cur_predicted]
            
            
        
            
            
        #     real = self.client_distribution[client_id]
            
        #     real = np.array(real)
        #     predicted = np.array(predicted)
            
        #     L1 = np.linalg.norm(predicted - real, ord=1)
        #     L1_distances.append(L1)

        #     cos = F.cosine_similarity(torch.from_numpy(predicted), torch.from_numpy(real), dim=0).item()
        #     cos_distances.append(1-cos)

        #     real = np.array(real) + 1e-4
        #     predicted = np.array(predicted) + 1e-4
        #     kl = stats.entropy(real, predicted)
        #     kl_distances.append(kl)
            
            
        #     dis = [j for j in range(self.num_class)]
        #     wasserstein = wasserstein_distance(dis, dis, real, predicted)
        #     wass_distances.append(wasserstein)
            
        #     M = (predicted + real) / 2
        #     js = 0.5 * entropy(predicted, M) + 0.5 * entropy(real, M)
        #     js_distances.append(js)
        

        # print(len(predited_delta))

        # print("average of kl distance: {}".format(sum(kl_distances)/len(predited_delta)))
        # print("average of L1 distance: {}".format(sum(L1_distances)/len(predited_delta)))
        # print("average of cos distance: {}".format(sum(cos_distances)/len(predited_delta)))
        # print("average of wass distance: {}".format(sum(wass_distances)/len(predited_delta)))
        # print("average js distance: {}".format(sum(js_distances)/len(predited_delta)))
        self.show_performance("new_way", predicted_dis)

    def train_stu_kd(self, target_delta, train_dataloader):

        param = deepcopy(self.global_params_dict)
        self.model.load_state_dict(param, strict=False)
        
        target_model = deepcopy(self.model)
        target_param = self.get_origin_model(target_delta)
        target_model.load_state_dict(target_param, strict=False)
        
        self.model.train()
        target_model.eval()
        
        criterion = nn.CrossEntropyLoss()
        optimizer = SGD(self.model.parameters(), lr=self.args.local_lr)
        
        for epoch in range(2):
            for x, y in train_dataloader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(x)
                with torch.no_grad():
                    target_logits = target_model(x)
                    # masked_logits = torch.zeros_like(logits)

                    # # 使用 scatter_ 将真实标签对应的 logits 值填充到全零张量中
                    # masked_logits.scatter_(1, y.unsqueeze(1), logits.gather(1, y.unsqueeze(1)))
                    
                loss = criterion(logits,  target_logits)
                loss.backward()
                optimizer.step()
        
        delta = OrderedDict()
        for (name, p0), p1 in zip(
            self.global_params_dict.items(), self.model.parameters()

        ):
            delta[name] = p0.to(self.device) - p1
        return delta
    
    def flatten(self, delta):
        flattened = []
        
        for name, param in delta.items():
            if 'classifier.weight' in name or 'classifier.bias' in name or (self.args.dataset == "food101" and 'fc.weight' in name):
            # if 'classifier' in name:
            # if 'conv2.weight' in name:
            # if 'fc.weight' in name:
                flattened.append(param.view(-1))
        return torch.cat(flattened, dim=0)
    
    def cadulate_distance(self, delta1, delta2):
        delta1 = self.flatten(delta1)
        delta2 = self.flatten(delta2)
        return F.cosine_similarity(delta1, delta2, dim=0).item()
    
    def active_gradient_solve():
        pass
    
    def passive_gradient_solve():
        pass
    
    def inference_from_gradient(self, delta):
        pass

    def shadow_fit(self, dataloader):
        self.model.train()
        for _ in range(self.args.local_epoch):
            for x, y in dataloader:
                if self.args.dataset != "agnews":
                    x, y = x.to(self.device), y.to(self.device)
                if len(x) <= 1:
                    continue
                self.optimizer.zero_grad()
                logit = self.model(x)
                loss = self.criterion(logit, y)
                loss.backward()
                self.optimizer.step()
    
    
    def shadow_train(self, dataloader):

        # self.model.load_state_dict(self.global_params_dict, strict=False)
        with torch.no_grad():
            for (name, new_param), param in zip(self.global_params_dict.items(), self.model.parameters()):
                param.data = deepcopy(new_param)

        params = trainable_params(self.model)

        self.shadow_fit(dataloader)

        new_weight = OrderedDict()
        for name, para in self.model.named_parameters():
            new_weight[name] = para

        delta = OrderedDict()
        for (name, p0), p1 in zip(
                self.global_params_dict.items(), trainable_params(self.model)
        ):
            delta[name] = p0.to(self.device) - p1
        # with torch.no_grad():
        #     shadow_model.eval()
        #     train_loss, test_loss = 0, 0
        #     train_correct, test_correct = 0, 0
        #     criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        #
        #
        #     length = 0
        #     for x, y in dataloader:
        #         x, y = x.to(self.device), y.to(self.device)
        #         logits = shadow_model(x)
        #         test_loss += criterion(logits, y).item()
        #         pred = torch.argmax(logits, -1)
        #         test_correct += (pred == y).sum().item()
        #         length += len(pred)
        # if (self.current_epoch+1) % 10 == 0:
        #     self.logger.log(
        #         "test_correct of {} at epoch {} achieve {:.4f}".format(shadow_id, self.current_epoch+1, test_correct / length)
        #     )
        return delta
        
        
    
    
    
    # def perform_attack(self, shadow_list, delta_list):
        
    #     rel = [{} for _ in range(self.client_num_in_total)]
    #     for client_id, delta in zip(self.selected_clients, delta_list):
    #         predicted_rel = []
    #         compare_rel = []
    #         self_rel = []
    #         for i in range(10):
    #             g = self.train_stu_kd(delta, self.load_shadow_data(self.class_datas[i][:500]))
    #             weight = g['classifier.weight'].detach().cpu().numpy()
                
    #             tmp = shadow_list[i]
    #             tmp_weight = shadow_list[i]['classifier.weight'].detach().cpu().numpy()
                
    #             cos_distance = self.cadulate_distance(g, shadow_list[i])
    #             predicted_rel.append(round(cos_distance,4))
                
    #             compare_cos_distance = self.cadulate_distance(delta, shadow_list[i])
    #             compare_rel.append(round(compare_cos_distance, 4))
                
    #             self_cos_distance = self.cadulate_distance(g, delta)
    #             self_rel.append(round(self_cos_distance, 4))
    #         max_value = max(predicted_rel)
    #         min_value = min(predicted_rel)
    #         predicted_rel = [(value - min_value) / (max_value - min_value) for value in predicted_rel]
    #         pre_sum = sum(predicted_rel)
    #         predicted_rel = [round(value / pre_sum, 4) for value in predicted_rel]
            
    #         max_value = max(compare_rel)
    #         min_value = min(compare_rel)
    #         compare_rel = [(value - min_value) / (max_value - min_value) for value in compare_rel]
    #         compare_sum = sum(compare_rel)
    #         compare_rel = [round(value / compare_sum, 4) for value in compare_rel]
            
    #         max_value = max(self_rel)
    #         min_value = min(self_rel)
    #         self_rel = [(value - min_value) / (max_value - min_value) for value in self_rel]
    #         self_sum = sum(self_rel)
    #         self_rel = [round(value / self_sum, 4) for value in self_rel]
            
    #         rel[client_id]["pre"] = predicted_rel
    #         rel[client_id]["true"] = self.client_distribution[client_id]
    #         rel[client_id]["compare"] = compare_rel
    #         rel[client_id]["self"] = self_rel
            
    #     return rel
    
    def get_rank(self, A):
        return np.linalg.matrix_rank(np.array(A))
    

    
    def calculate_metrics(self, result):
        avg_kl = 0
        compare_avg_kl = 0
        for rel in result:
            pre = rel["pre"]
            true = rel["true"]
            compare = rel["compare"]
            
            pre = [value + 1e-3 for value in pre]
            true = [value + 1e-3 for value in true]
            compare = [value + 1e-3 for value in compare]
            
            
            kl = round(entropy(true, pre), 4)
            rel["kl"] = kl
            avg_kl += kl
            

            kl = round(entropy(true,compare), 4)
            rel["compare_kl"] = kl
            compare_avg_kl += kl
        avg_kl = round(avg_kl / len(result), 4)
        compare_avg_kl = round(compare_avg_kl / len(result), 4)
 
        return rel


    def model_test(self, weight, testdata):
        
        test_model = deepcopy(self.model)
        test_model.load_state_dict(weight, strict=False)
        # with torch.no_grad():
        #     for (name, new_param), param in zip(weight.items(), self.model.parameters()):
        #         param.data = deepcopy(new_param)
        
        test_model.eval()
        train_loss, test_loss = 0, 0
        train_correct, test_correct = 0, 0
        total_num =  0
        criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        test_rel = {}
        
        params = trainable_params(test_model)

        class_correct = list(0. for i in range(self.num_class))
        class_total = list(0. for i in range(self.num_class))
        class_value = list(0. for i in range(self.num_class))

        if len(testdata) > 0:
            for x, y in testdata:
                if self.args.dataset != "agnews":
                    x, y = x.to(self.device), y.to(self.device)
                logits = test_model(x)
                confidnece = F.softmax(logits, dim=-1)
                test_loss += criterion(logits, y).item()
                pred = torch.argmax(logits, -1)
                test_correct += (pred == y).sum().item()

                c = (pred == y).squeeze()
                if c.dim() == 0:
                    label = y.item()
                    class_correct[label] += c.item()
                    class_total[label] += 1
                    class_value[label] += confidnece[label].item()
                else:
                    for i in range(len(y)):
                        label = y[i].item()
                        class_correct[label] += c[i].item()
                        class_total[label] += 1
                        class_value[label] += confidnece[i][label].item()
                total_num += len(y)

            acc_of_class = torch.tensor(class_correct) / torch.tensor(class_total)
            acc_of_class = [round(elem.item(), 5) for elem in acc_of_class]
            # formatted_output = ", ".join([f"{x:.{4}f}" for x in acc_of_class])
            # print(formatted_output)
            acc_total = test_correct / total_num
            test_rel["acc_of_class"] = acc_of_class
            test_rel["acc_total"] = acc_total
            test_rel["logit"] = class_value
        return test_rel


    
    def log_info(self):
        train_correct_before, train_correct_after = 0, 0
        test_correct_before, test_correct_after = 0, 0
        train_acc_before, train_acc_after = 0, 0
        test_acc_before, test_acc_after = 0, 0
        train_num_samples, test_num_samples = 0, 0

        # In the `user` split, there is no test data held by train clients, so plotting is unnecessary.
        if self.args.eval_test and self.args.dataset_args["split"] != "user":
            test_correct_before = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["test"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            test_correct_after = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["after"]["test"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            test_num_samples = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["test"][
                        "size"
                    ]
                    for cid in self.selected_clients
                ]
            )

            # for cid in self.selected_clients:
            #     self.logger.log(
            #         "client:{} train loss before: {} -> loss after: {}".format(cid, self.clients_metrics[cid][self.current_epoch]["before"]["train"]["loss"], self.clients_metrics[cid][self.current_epoch]["after"]["train"]["loss"])
            #     )
            #
            # for cid in self.selected_clients:
            #     self.logger.log(
            #         "client:{} test loss before: {} -> loss after: {}".format(cid, self.clients_metrics[cid][self.current_epoch]["before"]["test"]["loss"], self.clients_metrics[cid][self.current_epoch]["after"]["test"]["loss"])
            #     )

            # test_acc_before = (
            #         test_correct_before.sum(dim=-1, keepdim=True)
            #         / test_num_samples.sum()
            #         * 100.0
            # ).item()
            # self.logger.log(
            #     "test_acc_before: {}".format(test_acc_before)
            # )

            # test_acc_after = (
            #         test_correct_after.sum(dim=-1, keepdim=True)
            #         / test_num_samples.sum()
            #         * 100.0
            # ).item()
            # self.logger.log(
            #     "test_acc_after: {}".format(test_acc_after)
            # )
            
            # self.model_test_rel[self.current_epoch] = {
            #     "test_acc_before": test_acc_before,
            #     "test_acc_after": test_acc_after,
            # }

            if self.args.visible:
                opt1 = {
                    "title": self.viz_win_name,
                    "xlabel": "Communication Rounds",
                    "ylabel": "Accuracy",
                }
                self.viz.line(
                    [test_acc_before],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="test_acc(before)",
                    opts=opt1,
                )
                self.viz.line(
                    [test_acc_after],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="test_acc(after)",
                    opts=opt1,
                )


        if self.args.eval_train:
            train_correct_before = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["train"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            train_correct_after = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["after"]["train"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            train_num_samples = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["train"][
                        "size"
                    ]
                    for cid in self.selected_clients
                ]
            )

            train_acc_before = (
                    train_correct_before.sum(dim=-1, keepdim=True)
                    / train_num_samples.sum()
                    * 100.0
            ).item()
            train_acc_after = (
                    train_correct_after.sum(dim=-1, keepdim=True)
                    / train_num_samples.sum()
                    * 100.0
            ).item()
            if self.args.visible:
                self.viz.line(
                    [train_acc_before],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="train_acc(before)",
                    opts=dict(
                        title=self.viz_win_name,
                        xlabel="Communication Rounds",
                        ylabel="Accuracy",
                    ),
                )
                self.viz.line(
                    [train_acc_after],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="train_acc(after)",
                )

        if self.args.save_allstats:
            for client_id in self.selected_clients:
                self.clients_acc_stats[client_id][
                    self.current_epoch
                ] = "acc (train): {:.2f}% -> {:.2f}%, acc (test): {:.2f}% -> {:.2f}%".format(
                    train_acc_before, train_acc_after, test_acc_before, test_acc_after
                )

    def run(self):
        # if self.trainer is None:
        #     raise RuntimeError(
        #         "Specify your unique trainer or set `default_trainer` as True."
        #     )

        if self.args.visible:
            self.viz.close(win=self.viz_win_name)
            
        
        self.load_auxiliary_dataset()
        self.train()

        self.logger.log(
            "=" * 20, self.algo, "TEST RESULTS:", "=" * 20, self.test_results
        )

        self.check_convergence()



if __name__ == "__main__":
    server = FedAvgServer()
    server.run()
