"""
FedAvg Server with Secure Aggregation Support

This module implements FedAvg with pairwise masking secure aggregation.
The secure aggregation protocol ensures that individual client updates
are protected while the aggregated result remains correct.

Usage:
    python fedavg_secagg.py -d mnist -m lenet5 -ge 100 --secure_agg 1
"""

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
import time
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
# Import the client with secure aggregation support
from src.client.secagg_client import FedAvgClient, SecureAggregationMask
from src.config.resnet import ResNet18
from src.config.vgg import VGG




class FedAvgSecAggServer:
    """
    FedAvg Server with Secure Aggregation support.
    
    This server extends the standard FedAvg with pairwise masking secure aggregation.
    When --secure_agg is enabled, clients mask their gradient updates such that
    individual gradients are hidden but the aggregate is preserved.
    """
    
    def __init__(
            self,
            algo: str = "FedAvg-SecAgg",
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
        
        # Secure Aggregation settings
        self.secure_agg_enabled = getattr(self.args, 'secure_agg', 0) != 0
        self.mask_scale = getattr(self.args, 'mask_scale', 1e-3)
        
        # Passive attack state (for gradient disaggregation across rounds)
        # A: participation matrix, each row is a binary vector indicating which clients participated
        # B: aggregated gradient matrix, each row is the flattened classifier layer from global_delta
        self._passive_attack_A: List[List[int]] = []  # Participation matrix
        self._passive_attack_B: List[List[float]] = []  # Aggregated gradients
        self._passive_attack_solved = False  # Whether the system has been solved
        self._passive_attack_metrics: Dict[str, Dict[str, float]] = {}
        self._passive_attack_overhead: Dict[str, float] = {}
        self._direct_attack_overhead: Dict[str, float] = {}

        self.dataset_type = ''
        if self.args.alpha != 0:  # Dirichlet(alpha)
            self.dataset_type = 'a=' + str(self.args.alpha)
        elif self.args.classes != 0:  # randomly assign classes
            self.dataset_type = 'c=' + str(self.args.classes)
        else:
            self.dataset_type = 'iid'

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
            raise FileNotFoundError(f"Please partition {self.args.dataset} first.")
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
        if self.args.dataset == "fer2013":
            self.model = VGG('VGG16').to(self.device)
        elif self.args.dataset == "cifar10":
            self.model = ResNet18(10).to(self.device)
        elif self.args.dataset == "food101":
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 15)
            self.model = model.to(self.device)
        else:
            self.model = MODEL_DICT[self.args.model](self.args.dataset).to(self.device)

        self.trainable_params_name, init_trainable_params = trainable_params(
            self.model, requires_name=True
        )

        self.global_params_dict: OrderedDict[str, torch.nn.Parameter] = OrderedDict(
            zip(self.trainable_params_name, deepcopy(init_trainable_params))
        )
        self.prev_global_delta_dict: Optional[OrderedDict[str, torch.Tensor]] = None

        self.client_sample_stream = [
            random.sample(
                self.train_clients, int(self.client_num_in_total * self.args.join_ratio)
            )
            for _ in range(self.args.global_epoch)
        ]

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
                range(self.args.global_epoch),
                "[bold green]Training...",
                console=self.logger,
            )
            if not self.args.log
            else tqdm(range(self.args.global_epoch), "Training...")
        )

        # auxiliary data
        self.auxdata = []
        self.auxloader = None

        self.acc_of_client = {key: {"acc_of_class": [], "test_correct": []} for key in range(self.client_num_in_total)}

        # Per-round per-client timing data
        self.round_client_timing: Dict[int, Dict[int, Dict[str, float]]] = {}  # {round: {client_id: {train_time, synth_time}}}

        self.client_defense_enabled = getattr(self.args, 'client_defense', 0) != 0
        defense_tag = ""
        if self.client_defense_enabled:
            defense_tag = "_" + getattr(self.args, 'defense_synth_method', 'realsample')

        os.makedirs(str(LOG_DIR), exist_ok=True)
        self.acc_log_f = open(str(LOG_DIR / f"accuracy_{self.args.dataset}_{self.dataset_type}{defense_tag}.jsonl"), "w")

        self.logger.log("=" * 20, "ALGORITHM:", self.algo, "=" * 20)
        self.logger.log("Experiment Arguments:", dict(self.args._get_kwargs()))
        
        # Log secure aggregation status
        if self.secure_agg_enabled:
            self.logger.log(f"[SecAgg] Secure Aggregation ENABLED with mask_scale={self.mask_scale}")
        else:
            self.logger.log("[SecAgg] Secure Aggregation DISABLED")
        
        # Log client defense status
        if self.client_defense_enabled:
            defense_method = getattr(self.args, 'defense_synth_method', 'realsample')
            self.logger.log(f"[Defense] Client Defense ENABLED with method={defense_method}")
        else:
            self.logger.log("[Defense] Client Defense DISABLED")

        # init trainer
        self.trainer = None

        if self.args.dataset == 'cifar10':
            transform = Compose([
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(MEAN[self.args.dataset], STD[self.args.dataset])
            ])
            target_transform = None
        elif self.args.dataset == "fer2013":
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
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

        # Create clients with secure aggregation support
        for i in range(self.client_num_in_total):
            if default_trainer:
                # Pass total_clients for secure aggregation initialization
                client = FedAvgClient(
                    deepcopy(self.model), 
                    self.args, 
                    self.logger, 
                    i, 
                    self.dataset, 
                    data_indices,
                    total_clients=self.client_num_in_total  # Enable SecAgg
                )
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
    
        if self.args.dataset == "agwnews" or self.args.dataset == "cifar10":
            self.optimizer = Adam(
                trainable_params(self.model),
                self.args.local_lr,
            )
        else:
            self.optimizer = SGD(
                trainable_params(self.model),
                self.args.local_lr,
                self.args.momentum,
                self.args.weight_decay,
            )
        self.criterion = nn.CrossEntropyLoss().to(self.device)
    
    
    def train(self):
        """
        Main training loop with secure aggregation support.
        
        For each round:
        1. Select participating clients
        2. Set round info for each client (for SecAgg mask generation)
        3. Clients train and return masked deltas
        4. Server aggregates (masks cancel out)
        
        Note: During passive attack accumulation, the global model is frozen
        to ensure consistent gradients across rounds for disaggregation.
        """
        clients_delta = [None] * self.client_num_in_total
        
        for E in self.train_progress_bar:
            self.current_epoch = E
            if (E + 1) % self.args.verbose_gap == 0:
                self.logger.log("-" * 26, f"TRAINING EPOCH: {E + 1}", "-" * 26)
 
            self.selected_clients = self.client_sample_stream[E]
            
            # Log SecAgg info periodically
            if self.secure_agg_enabled and (E + 1) % self.args.verbose_gap == 0:
                self.logger.log(f"[SecAgg] Round {E+1}: {len(self.selected_clients)} clients participating")

            delta_cache = []
            weight_cache = []
            defense_overhead_cache = []
            self.round_client_timing[E] = {}

            for client_id in self.selected_clients:
                # Set round information for secure aggregation and defense
                if self.secure_agg_enabled or self.args.client_defense:
                    self.clients[client_id].set_round_info(
                        current_round=E,
                        participating_clients=self.selected_clients
                    )

                if self.prev_global_delta_dict is not None:
                    self.clients[client_id].set_defense_global_delta(
                        self.prev_global_delta_dict
                    )

                delta, weight, self.clients_metrics[client_id][E], defense_overhead = self.clients[client_id].train(
                    client_id=client_id,
                    new_parameters=deepcopy(self.global_params_dict),
                    verbose=((E + 1) % self.args.verbose_gap) == 0,
                )
                delta_cache.append(delta)
                weight_cache.append(weight)
                defense_overhead_cache.append(defense_overhead)
                
                # Store per-round per-client timing
                self.round_client_timing[E][client_id] = {
                    "train_time": defense_overhead.get("round_train_time", 0),
                    "synth_time": defense_overhead.get("round_synth_time", 0),
                }

            # Aggregate deltas (masks will cancel out if SecAgg is enabled)
            next_global_params_dict, global_delta = self.aggregate(delta_cache, weight_cache)
            
            global_delta_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
            for name, param in next_global_params_dict.items():
                global_delta_dict[name] = param - self.global_params_dict[name]

            self.prev_global_delta_dict = global_delta_dict

            # === Passive Attack: New Way uses disaggregated gradients ===
            # self.passive_gradient_attack(
            #     global_delta=global_delta,
            #     selected_clients=self.selected_clients,
            #     current_epoch=E,
            #     attack_methods=["new_way"],
            # )

            # === Direct Attack: Use original gradients for distribution inference ===
            # if not self.secure_agg_enabled and (E + 1) % self.args.verbose_gap == 0:
            # self.direct_gradient_attack(
            #     delta_cache=delta_cache,
            #     selected_clients=self.selected_clients,
            #     attack_methods=["new_way"],
            # )

            # Update global model normally
            self.global_params_dict = next_global_params_dict

            # Log per-round test accuracy
            acc_before, acc_after, total = 0.0, 0.0, 0.0
            for cid in self.selected_clients:
                m = self.clients_metrics[cid][E]
                n = max(m["before"]["test"]["size"], 1)
                acc_before += m["before"]["test"]["correct"] / n * 100
                acc_after += m["after"]["test"]["correct"] / n * 100
                total += 1
            if total > 0:
                acc_before_val = acc_before / total
                acc_after_val = acc_after / total
                self.logger.log(
                    f"[Round {E+1:3d}] test accuracy: "
                    f"{acc_before_val:.2f}% -> {acc_after_val:.2f}%"
                )
                self.acc_log_f.write(
                    json.dumps({"round": E + 1, "acc_before": round(acc_before_val, 4), "acc_after": round(acc_after_val, 4)}) + "\n"
                )
                self.acc_log_f.flush()


    def test(self):
        loss_before, loss_after = [], []
        correct_before, correct_after = [], []
        num_samples = []
        all_clients = list(range(self.client_num_in_total))

        class_correct_before = [0] * self.num_class
        class_correct_after = [0] * self.num_class
        class_total = [0] * self.num_class

        client_per_class = {}
        client_defense_overhead = {}

        for client_id in all_clients:
            client_local_params = self.generate_client_params(client_id)
            stats = self.clients[client_id].test(client_id, client_local_params)

            correct_before.append(stats["before"]["test"]["correct"])
            correct_after.append(stats["after"]["test"]["correct"])
            loss_before.append(stats["before"]["test"]["loss"])
            loss_after.append(stats["after"]["test"]["loss"])
            num_samples.append(stats["before"]["test"]["size"])

            cb = stats["before"]["test"]["class_correct"]
            ca = stats["after"]["test"]["class_correct"]
            ct = stats["before"]["test"]["class_total"]

            for c in range(self.num_class):
                class_correct_before[c] += cb[c]
                class_correct_after[c] += ca[c]
                class_total[c] += ct[c]

            per_class_before = {}
            per_class_after = {}
            for c in range(self.num_class):
                per_class_before[c] = round(cb[c] / ct[c] * 100, 2) if ct[c] > 0 else 0.0
                per_class_after[c] = round(ca[c] / ct[c] * 100, 2) if ct[c] > 0 else 0.0
            client_per_class[client_id] = {
                "before": per_class_before,
                "after": per_class_after,
                "class_total": {c: ct[c] for c in range(self.num_class)},
            }

            defense = self.clients[client_id].defense
            client_defense_overhead[client_id] = {
                "time": round(defense.cumulative_time, 4),
                "synth_time": round(defense.cumulative_synth_time, 4),
                "synth_bytes": defense.cumulative_synth_bytes,
                "synth_count": len(defense.synthetic_samples),
            }

        loss_before = torch.tensor(loss_before)
        loss_after = torch.tensor(loss_after)
        correct_before = torch.tensor(correct_before)
        correct_after = torch.tensor(correct_after)
        num_samples = torch.tensor(num_samples)

        total_samples = num_samples.sum().item()
        acc_before_final = correct_before.sum().item() / max(total_samples, 1) * 100
        acc_after_final = correct_after.sum().item() / max(total_samples, 1) * 100

        per_class_acc_before = {}
        per_class_acc_after = {}
        for c in range(self.num_class):
            if class_total[c] > 0:
                per_class_acc_before[c] = round(class_correct_before[c] / class_total[c] * 100, 2)
                per_class_acc_after[c] = round(class_correct_after[c] / class_total[c] * 100, 2)
            else:
                per_class_acc_before[c] = 0.0
                per_class_acc_after[c] = 0.0

        total_defense_time = sum(d["time"] for d in client_defense_overhead.values())
        total_synth_time = sum(d.get("synth_time", 0) for d in client_defense_overhead.values())
        total_defense_bytes = sum(d["synth_bytes"] for d in client_defense_overhead.values())
        total_synth_count = sum(d["synth_count"] for d in client_defense_overhead.values())
        avg_defense_time = total_defense_time / len(all_clients) if all_clients else 0
        avg_synth_time = total_synth_time / len(all_clients) if all_clients else 0

        self.test_results[self.current_epoch + 1] = {
            "loss": "{:.4f} -> {:.4f}".format(
                loss_before.sum().item() / max(total_samples, 1),
                loss_after.sum().item() / max(total_samples, 1),
            ),
            "accuracy": "{:.2f}% -> {:.2f}%".format(acc_before_final, acc_after_final),
            "num_clients": len(all_clients),
            "total_samples": int(total_samples),
            "per_class_acc_before": per_class_acc_before,
            "per_class_acc_after": per_class_acc_after,
        }

        self.logger.log(f"[FinalTest] Overall: {acc_before_final:.2f}% -> {acc_after_final:.2f}%")
        for c in range(self.num_class):
            self.logger.log(
                f"  class {c}: {per_class_acc_before[c]:.2f}% -> {per_class_acc_after[c]:.2f}%  (n={class_total[c]})"
            )

        if self.client_defense_enabled:
            self.logger.log(f"[DefenseOverhead] Total time: {total_defense_time:.3f}s, Avg per client: {avg_defense_time:.3f}s")
            self.logger.log(f"[DefenseOverhead] Total synth time: {total_synth_time:.3f}s, Avg per client: {avg_synth_time:.3f}s")
            self.logger.log(f"[DefenseOverhead] Total synth samples: {total_synth_count}, Total space: {total_defense_bytes / 1024:.1f}KB")

        # Log attack overhead if available
        if self._passive_attack_overhead:
            self.logger.log(f"[AttackOverhead] Passive Phase1 (Disaggregation): {self._passive_attack_overhead.get('phase1_time', 0):.3f}s, Space: {self._passive_attack_overhead.get('phase1_space', 0) / 1024:.1f}KB")
            self.logger.log(f"[AttackOverhead] Passive Phase2 (Inference): {self._passive_attack_overhead.get('phase2_time', 0):.3f}s, Space: {self._passive_attack_overhead.get('phase2_space', 0) / 1024:.1f}KB")
            for method, t in self._passive_attack_overhead.get('method_times', {}).items():
                s = self._passive_attack_overhead.get('method_spaces', {}).get(method, 0)
                self.logger.log(f"  - {method}: {t:.3f}s, Space: {s / 1024:.1f}KB")
        if self._direct_attack_overhead:
            self.logger.log(f"[AttackOverhead] Direct Attack: {self._direct_attack_overhead.get('time', 0):.3f}s, Space: {self._direct_attack_overhead.get('space', 0) / 1024:.1f}KB")
            for method, t in self._direct_attack_overhead.get('method_times', {}).items():
                s = self._direct_attack_overhead.get('method_spaces', {}).get(method, 0)
                self.logger.log(f"  - {method}: {t:.3f}s, Space: {s / 1024:.1f}KB")

        self.acc_log_f.write(
            json.dumps({
                "type": "final_test",
                "num_clients": len(all_clients),
                "acc_before": round(acc_before_final, 4),
                "acc_after": round(acc_after_final, 4),
                "per_class_acc_before": per_class_acc_before,
                "per_class_acc_after": per_class_acc_after,
                "class_total": {c: class_total[c] for c in range(self.num_class)},
                "client_per_class": client_per_class,
                "defense_overhead": {
                    "total_time": round(total_defense_time, 4),
                    "avg_time_per_client": round(avg_defense_time, 4),
                    "total_synth_time": round(total_synth_time, 4),
                    "avg_synth_time_per_client": round(avg_synth_time, 4),
                    "total_synth_bytes": total_defense_bytes,
                    "total_synth_count": total_synth_count,
                    "per_client": client_defense_overhead,
                },
                "passive_attack_overhead": self._passive_attack_overhead,
                "direct_attack_overhead": self._direct_attack_overhead,
                "round_client_timing": {str(r): {str(c): t for c, t in clients.items()} for r, clients in self.round_client_timing.items()},
            }) + "\n"
        )
        self.acc_log_f.flush()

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
        """
        Aggregate client deltas with FedAvg.
        
        When secure aggregation is enabled, the masks applied by clients
        will cancel out during aggregation, leaving the true aggregate.
        """
        next_global_params_dict = deepcopy(self.global_params_dict)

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
        num_classes = len(ori_dataset.classes)

        targets_numpy = self.dataset.targets
        total_num = len(targets_numpy)
        start_index = int(total_num * 0.1)
        class_samples = [[] for _ in range(self.num_class)]
        for i in range(start_index, total_num):
            class_samples[targets_numpy[i]].append(i)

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


    def model_test(self, weight, testdata):
        
        test_model = deepcopy(self.model)
        test_model.load_state_dict(weight, strict=False)
        
        test_model.eval()
        train_loss, test_loss = 0, 0
        train_correct, test_correct = 0, 0
        total_num = 0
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
            acc_total = test_correct / total_num
            test_rel["acc_of_class"] = acc_of_class
            test_rel["acc_total"] = acc_total
            test_rel["logit"] = class_value
        return test_rel

    
    def flatten(self, delta):
        flattened = []
        
        for name, param in delta.items():
            if 'classifier.weight' in name or 'classifier.bias' in name or (self.args.dataset == "food101" and 'fc.weight' in name):
                flattened.append(param.view(-1))
        return torch.cat(flattened, dim=0)
    
    def cadulate_distance(self, delta1, delta2):
        delta1 = self.flatten(delta1)
        delta2 = self.flatten(delta2)
        return F.cosine_similarity(delta1, delta2, dim=0).item()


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
        return delta
    
    def get_rank(self, A):
        return np.linalg.matrix_rank(np.array(A))


    def run(self):
        if self.args.visible:
            self.viz.close(win=self.viz_win_name)
             
        self.load_auxiliary_dataset()
        self.train()

        self.test()

        self.logger.log(
            "=" * 20, self.algo, "TEST RESULTS:", "=" * 20, self.test_results
        )

        self.check_convergence()
        self.acc_log_f.close()

    # ==================== Passive Gradient Attack Methods ====================
    # 
    # These methods extract individual client gradients from aggregated updates
    # by solving a linear system across multiple FL rounds, then apply 
    # distribution inference attacks on the recovered gradients.
    #
    # Attack Mechanism:
    #   Phase 1 - Gradient Disaggregation:
    #     - Build participation matrix A (binary vectors of client participation)
    #     - Collect aggregated gradients B (global_delta per round)
    #     - When rank(A) == num_clients, solve A @ X = B to recover individual gradients
    #
    #   Phase 2 - Distribution Inference (on recovered gradients):
    #     - CCS (Classifier Bias Attack)
    #     - DECAF (Gradient Decomposition Attack)
    #     - New Way (NNLS + SGD optimization based attack)
    # ==========================================================================

    def passive_gradient_attack(
        self,
        global_delta: List[torch.Tensor],
        selected_clients: List[int],
        current_epoch: int,
        attack_methods: List[str] = None
    ) -> Dict[str, List[List[float]]]:
        """
        Passive attack to extract individual client gradients from aggregated updates.
        
        This is a stateful function that accumulates participation patterns across
        multiple FL rounds. When the system becomes solvable (rank == num_clients),
        it disaggregates the global gradients to recover individual client gradients,
        then applies distribution inference attacks.
        
        The attack exploits the fact that:
            global_gradient = Σ (participated[i] * client_gradient[i])
        
        By collecting enough rounds with different participation patterns,
        we can solve for individual client gradients.
        
        Args:
            global_delta: Aggregated global gradient delta (list of tensors)
            selected_clients: List of client IDs that participated in this round
            current_epoch: Current training epoch/round
            attack_methods: List of attack methods to run. Options:
                - "ccs": Classifier bias-based attack
                - "decaf": Gradient decomposition attack  
                - "new_way": NNLS + SGD optimization attack
                - "all": Run all available methods (default)
                
        Returns:
            Dictionary mapping attack method names to predicted distributions.
            Returns empty dict if system not yet solvable.
            When solvable:
            {
                "ccs": [[dist for client 0], [dist for client 1], ...],
                "decaf": [[dist for client 0], [dist for client 1], ...],
                "new_way": [[dist for client 0], [dist for client 1], ...],
            }
            
        Example:
            >>> # Call every round to accumulate data
            >>> results = server.passive_gradient_attack(
            ...     global_delta=global_delta,
            ...     selected_clients=self.selected_clients,
            ...     current_epoch=E,
            ...     attack_methods=["ccs", "decaf", "new_way"]
            ... )
            >>> if results:  # System was solvable
            ...     print(results["ccs"][0])  # Predicted distribution for client 0
        """
        if attack_methods is None:
            attack_methods = ["all"]
        
        if "all" in attack_methods:
            attack_methods = ["ccs", "decaf", "new_way"]
        
        # Phase 1: Accumulate participation data
        # Build participation vector for this round
        participated_client = [0 for _ in range(self.client_num_in_total)]
        for client_id in selected_clients:
            participated_client[client_id] = 1
        
        # Check if adding this round increases rank
        pre_rank = self.get_rank(self._passive_attack_A) if self._passive_attack_A else 0
        next_A = list(self._passive_attack_A)
        next_A.append(participated_client)
        rank = self.get_rank(next_A)
        
        self.logger.log(f"[PassiveAttack] Epoch {current_epoch}: rank = {rank}/{self.client_num_in_total}")
        
        if rank > pre_rank:
            # This round adds new information, include it
            self._passive_attack_A = next_A
            
            # Extract classifier layer gradients from global_delta
            b = self._extract_classifier_gradient(global_delta)
            self._passive_attack_B.append(b)
        
        # Check if system is solvable
        if rank < self.client_num_in_total:
            # Not enough rounds yet
            return {}
        
        # Phase 2: Solve the linear system to recover individual gradients
        self.logger.log(f"[PassiveAttack] System solvable! Disaggregating gradients...")
        self._passive_attack_solved = True
        
        # Timing for Phase 1: Gradient Disaggregation
        t_phase1_start = time.perf_counter()
        
        # Solve A @ X = B using least squares
        ndarray_A = np.array(self._passive_attack_A)
        ndarray_B = np.array(self._passive_attack_B)
        
        lstsq_x, _, _, _ = np.linalg.lstsq(ndarray_A, ndarray_B, rcond=None)
        
        # Optional: Refine with gradient descent
        m, n = ndarray_A.shape
        _, k = ndarray_B.shape
        np_X = np.zeros((n, k))
        
        max_iter = 3000
        eta = 1e-2
        for i in range(max_iter):
            gradient = ndarray_A.T @ (ndarray_A @ np_X - ndarray_B)
            np_X = np_X - eta * gradient
            loss = np.linalg.norm(ndarray_A @ np_X - ndarray_B) ** 2 / 2
            
            if loss < 1e-9:
                self.logger.log(f"[PassiveAttack] GD converged at iteration {i+1}")
                break
        
        # Reconstruct gradient OrderedDicts for each client
        solved_gradients = self._reconstruct_gradients(lstsq_x, global_delta)
        
        t_phase1_end = time.perf_counter()
        phase1_time = t_phase1_end - t_phase1_start
        phase1_space = ndarray_A.nbytes + ndarray_B.nbytes + lstsq_x.nbytes + np_X.nbytes
        
        # Log reconstruction quality
        self.logger.log(f"[PassiveAttack] Reconstructed gradients for {len(solved_gradients)} clients")
        self.logger.log(f"[PassiveAttack] Phase 1 (Disaggregation): {phase1_time:.3f}s, Space: {phase1_space / 1024:.1f}KB")
        
        # Phase 2: Run distribution inference attacks on recovered gradients
        t_phase2_start = time.perf_counter()
        
        results = {}
        attack_times = {}
        attack_spaces = {}
        
        # Generate shadow gradients for reference
        shadow_delta = self._generate_shadow_gradients()
        
        # Extract classifier weights from shadow gradients for new_way
        shadow_delta_list = []
        for delta in shadow_delta:
            for name, param in delta.items():
                if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    shadow_delta_list.append(param.detach().cpu().numpy())
        
        # Create client ID list (all clients since we recovered all gradients)
        all_clients = list(range(self.client_num_in_total))
        
        # Run selected attack methods on RECOVERED gradients with individual timing
        if "ccs" in attack_methods:
            t_method = time.perf_counter()
            results["ccs"] = self._attack_ccs(shadow_delta, solved_gradients, all_clients)
            attack_times["ccs"] = time.perf_counter() - t_method
            attack_spaces["ccs"] = sum(p.detach().cpu().numpy().nbytes for delta in shadow_delta for p in delta.values())
            
        if "decaf" in attack_methods:
            t_method = time.perf_counter()
            results["decaf"] = self._attack_decaf(solved_gradients, all_clients)
            attack_times["decaf"] = time.perf_counter() - t_method
            attack_spaces["decaf"] = sum(p.detach().cpu().numpy().nbytes for delta in solved_gradients for p in delta.values())
            
        if "new_way" in attack_methods:
            t_method = time.perf_counter()
            results["new_way"] = self._attack_new_way(
                shadow_delta_list, solved_gradients, all_clients
            )
            attack_times["new_way"] = time.perf_counter() - t_method
            attack_spaces["new_way"] = sum(g.nbytes for g in shadow_delta_list)
        
        t_phase2_end = time.perf_counter()
        phase2_time = t_phase2_end - t_phase2_start
        
        # Calculate space for shadow gradients
        phase2_space = sum(p.detach().cpu().numpy().nbytes for delta in shadow_delta for p in delta.values())
        phase2_space += sum(g.nbytes for g in shadow_delta_list)
        
        # Log performance metrics for passive attack (using disaggregated gradients)
        self.logger.log(f"[PassiveAttack] Distribution inference completed (disaggregated gradients)")
        self.logger.log(f"[PassiveAttack] Phase 2 (Inference): {phase2_time:.3f}s, Space: {phase2_space / 1024:.1f}KB")
        for method_name in attack_times:
            self.logger.log(f"  - {method_name}: {attack_times[method_name]:.3f}s, Space: {attack_spaces[method_name] / 1024:.1f}KB")
        
        # Store attack overhead
        self._passive_attack_overhead = {
            "phase1_time": round(phase1_time, 4),
            "phase1_space": phase1_space,
            "phase2_time": round(phase2_time, 4),
            "phase2_space": phase2_space,
            "total_time": round(phase1_time + phase2_time, 4),
            "total_space": phase1_space + phase2_space,
            "method_times": {k: round(v, 4) for k, v in attack_times.items()},
            "method_spaces": attack_spaces,
        }
        for method_name, predictions in results.items():
            if predictions:
                metrics = self._log_attack_performance(
                    f"passive_{method_name}", predictions, all_clients
                )
                self._passive_attack_metrics[method_name] = metrics

        random_predictions = self._random_guess_distributions(
            all_clients, seed=self.args.seed + current_epoch
        )
        self._log_attack_performance("random_guess", random_predictions, all_clients)

        if results.get("new_way"):
            self._append_secure_rel()
        
        # Drop the oldest round to allow continuous solving on a sliding window
        # This mirrors the "solve -> discard earliest -> keep accumulating" flow.
        if self._passive_attack_A and self._passive_attack_B:
            self._passive_attack_A.pop(0)
            self._passive_attack_B.pop(0)
            self._passive_attack_solved = False
            self.logger.log("[PassiveAttack] Dropped oldest round; continue accumulating")

        return results

    def direct_gradient_attack(
        self,
        delta_cache: List[OrderedDict],
        selected_clients: List[int],
        attack_methods: List[str] = None
    ) -> Dict[str, List[List[float]]]:
        """
        Direct gradient attack: Use original uploaded gradients (no secure aggregation).
        
        This serves as a baseline to compare against passive attack effectiveness.
        When SecAgg is disabled, this shows the attack performance without protection.
        When SecAgg is enabled, this shows what an attacker could achieve if they
        had access to individual gradients (which they shouldn't).
        
        Args:
            delta_cache: Original client gradient deltas (unmasked)
            selected_clients: List of participating client IDs
            attack_methods: List of attack methods to use
            
        Returns:
            Dict mapping method names to predicted distributions
        """
        if attack_methods is None:
            attack_methods = ["all"]
        
        if "all" in attack_methods:
            attack_methods = ["ccs", "decaf", "new_way"]
        
        t_start = time.perf_counter()
        results = {}
        attack_times = {}
        attack_spaces = {}
        
        # Generate shadow gradients for reference
        shadow_delta = self._generate_shadow_gradients()
        
        # Extract classifier weights from shadow gradients for new_way
        shadow_delta_list = []
        for delta in shadow_delta:
            for name, param in delta.items():
                if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    shadow_delta_list.append(param.detach().cpu().numpy())
        
        # Run selected attack methods on ORIGINAL gradients with individual timing
        if "ccs" in attack_methods:
            t_method = time.perf_counter()
            results["ccs"] = self._attack_ccs(shadow_delta, delta_cache, selected_clients)
            attack_times["ccs"] = time.perf_counter() - t_method
            attack_spaces["ccs"] = sum(p.detach().cpu().numpy().nbytes for delta in shadow_delta for p in delta.values())
            
        if "decaf" in attack_methods:
            t_method = time.perf_counter()
            results["decaf"] = self._attack_decaf(delta_cache, selected_clients)
            attack_times["decaf"] = time.perf_counter() - t_method
            attack_spaces["decaf"] = sum(p.detach().cpu().numpy().nbytes for delta in delta_cache for p in delta.values())
            
        if "new_way" in attack_methods:
            t_method = time.perf_counter()
            results["new_way"] = self._attack_new_way(
                shadow_delta_list, delta_cache, selected_clients
            )
            attack_times["new_way"] = time.perf_counter() - t_method
            attack_spaces["new_way"] = sum(g.nbytes for g in shadow_delta_list)
        
        t_end = time.perf_counter()
        attack_time = t_end - t_start
        
        # Calculate space for shadow gradients and delta_cache
        shadow_space = sum(p.detach().cpu().numpy().nbytes for delta in shadow_delta for p in delta.values())
        shadow_space += sum(g.nbytes for g in shadow_delta_list)
        delta_space = sum(p.detach().cpu().numpy().nbytes for delta in delta_cache for p in delta.values())
        total_space = shadow_space + delta_space
        
        # Store attack overhead
        self._direct_attack_overhead = {
            "time": round(attack_time, 4),
            "space": total_space,
            "method_times": {k: round(v, 4) for k, v in attack_times.items()},
            "method_spaces": attack_spaces,
        }
        
        # Log performance metrics for direct attack (using original gradients)
        self.logger.log(f"[DirectAttack] Distribution inference completed (original gradients)")
        self.logger.log(f"[DirectAttack] Time: {attack_time:.3f}s, Space: {total_space / 1024:.1f}KB")
        for method_name in attack_times:
            self.logger.log(f"  - {method_name}: {attack_times[method_name]:.3f}s, Space: {attack_spaces[method_name] / 1024:.1f}KB")
        for method_name, predictions in results.items():
            if predictions:
                self._log_attack_performance(
                    f"direct_{method_name}", predictions, selected_clients
                )

        random_predictions = self._random_guess_distributions(
            selected_clients, seed=self.args.seed
        )
        self._log_attack_performance("random_guess", random_predictions, selected_clients)
        
        return results

    def _extract_classifier_gradient(self, global_delta: List[torch.Tensor]) -> List[float]:
        """
        Extract and flatten classifier layer gradients from global_delta.
        
        Args:
            global_delta: List of gradient tensors (one per layer)
            
        Returns:
            Flattened list of classifier weight and bias gradients
        """
        if self.args.dataset == "food101":
            weight = global_delta[60].flatten()
            bias = global_delta[61].flatten()
        elif self.args.dataset == "agnews":
            weight = global_delta[1].flatten()
            bias = global_delta[2].flatten()
        else:
            # Default: mnist, fmnist, cifar10, etc.
            weight = global_delta[12].flatten()
            bias = global_delta[13].flatten()
        
        return torch.cat((weight, bias), dim=0).tolist()

    def _reconstruct_gradients(
        self,
        solved_x: np.ndarray,
        global_delta: List[torch.Tensor]
    ) -> List[OrderedDict]:
        """
        Reconstruct gradient OrderedDicts from solved linear system.
        
        Args:
            solved_x: Solution matrix from lstsq, shape (num_clients, gradient_dim)
            global_delta: Reference for gradient shapes
            
        Returns:
            List of OrderedDicts, one per client, containing classifier gradients
        """
        solved_gradients = []
        
        # Get shapes from global_delta
        if self.args.dataset == "food101":
            w_shape = global_delta[60].shape
            b_shape = global_delta[61].shape
            len_w = global_delta[60].numel()
            len_b = global_delta[61].numel()
            weight_key = "fc.weight"
            bias_key = "fc.bias"
        elif self.args.dataset == "agnews":
            w_shape = global_delta[1].shape
            b_shape = global_delta[2].shape
            len_w = global_delta[1].numel()
            len_b = global_delta[2].numel()
            weight_key = "classifier.weight"
            bias_key = "classifier.bias"
        else:
            # Default: mnist, fmnist, etc.
            w_shape = global_delta[12].shape
            b_shape = global_delta[13].shape
            len_w = global_delta[12].numel()
            len_b = global_delta[13].numel()
            weight_key = "classifier.weight"
            bias_key = "classifier.bias"
        
        for client_gradient in solved_x:
            solved_w = client_gradient[:len_w].reshape(w_shape)
            solved_b = client_gradient[len_w:len_w + len_b].reshape(b_shape)
            
            restored_dict = OrderedDict()
            restored_dict[weight_key] = torch.tensor(solved_w, device=self.device)
            restored_dict[bias_key] = torch.tensor(solved_b, device=self.device)
            solved_gradients.append(restored_dict)
        
        return solved_gradients

    def reset_passive_attack_state(self):
        """Reset the passive attack state to allow re-running the attack."""
        self._passive_attack_A = []
        self._passive_attack_B = []
        self._passive_attack_solved = False
        self.logger.log("[PassiveAttack] State reset")

    def _generate_shadow_gradients(self) -> List[OrderedDict]:
        """
        Generate shadow gradients using auxiliary data for each class.
        
        Returns:
            List of gradient deltas, one for each class
        """
        shadow_delta = []
        for i in range(self.num_class):
            if len(self.class_datas[i]) > 0:
                shadow_delta.append(
                    self.shadow_train(self.load_shadow_data(self.class_datas[i][:30]))
                )
            else:
                # Create zero gradient if no data for this class
                zero_delta = OrderedDict()
                for name, param in self.global_params_dict.items():
                    zero_delta[name] = torch.zeros_like(param)
                shadow_delta.append(zero_delta)
        return shadow_delta

    def _attack_ccs(
        self,
        shadow_delta: List[OrderedDict],
        delta_cache: List[OrderedDict],
        selected_clients: List[int]
    ) -> List[List[float]]:
        """
        CCS Attack: Infer distribution using classifier bias gradients.
        
        The attack exploits the relationship between classifier bias gradients
        and class frequencies in the client's local data.
        
        Args:
            shadow_delta: Reference gradients for each class
            delta_cache: Client gradient deltas
            selected_clients: List of participating client IDs
            
        Returns:
            Predicted distributions for each client
        """
        # Extract bias gradients from shadow models
        B = []
        for param in shadow_delta:
            bias_key = "fc.bias" if self.args.dataset == "food101" else "classifier.bias"
            if bias_key in param:
                B.append(param[bias_key].cpu().detach().tolist())
            else:
                # Fallback: try to find any bias in classifier
                for name, p in param.items():
                    if 'bias' in name and ('classifier' in name or 'fc' in name):
                        B.append(p.cpu().detach().tolist())
                        break
        
        if not B:
            self.logger.log("[CCS] Warning: No classifier bias found, skipping CCS attack")
            return []
        
        B = np.array(B, dtype=np.float32).T
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        
        for i, client_id in enumerate(selected_clients):
            # Get client's bias gradient
            delta = delta_cache[i]
            bias_key = "fc.bias" if self.args.dataset == "food101" else "classifier.bias"
            
            if bias_key not in delta:
                continue
                
            b = np.array(delta[bias_key].cpu().detach().tolist(), dtype=np.float32)
            
            # Solve least squares: B @ x = b
            pre, residuals, rank, s = np.linalg.lstsq(B, b, rcond=None)
            
            # Normalize predictions
            min_value, max_value = min(pre), max(pre)
            if max_value != min_value:
                pre = [(x - min_value) / (max_value - min_value) for x in pre]
            else:
                pre = [0] * len(pre)
            
            total = sum(pre)
            if total > 0:
                pre = [x / total for x in pre]
            
            predicted_dis[client_id] = list(pre)
        
        return predicted_dis

    def _attack_decaf(
        self,
        delta_cache: List[OrderedDict],
        selected_clients: List[int]
    ) -> List[List[float]]:
        """
        DECAF Attack: Gradient decomposition-based distribution inference.
        
        This attack decomposes client gradients into class-specific components
        to infer the data distribution.
        
        Args:
            delta_cache: Client gradient deltas
            selected_clients: List of participating client IDs
            
        Returns:
            Predicted distributions for each client
        """
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        
        # Extract classifier weights from client deltas
        delta_list = []
        for param in delta_cache:
            for name, p in param.items():
                if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    delta_list.append(torch.flatten(p.detach().cpu()).numpy())
        
        for i, client_id in enumerate(selected_clients):
            if i >= len(delta_list):
                continue
                
            delta = delta_list[i]
            
            # Identify null classes (classes not present in client data)
            null_class = self._class_remove(delta)
            
            # Generate shadow gradients for non-null classes
            shadow_delta = self._gradient_base_construction(null_class)
            
            # Decompose gradient to estimate distribution
            dis = self._cleas_decomposition(shadow_delta, delta)
            
            # Reconstruct full distribution
            pred_dis = []
            m = 0
            sum_value = sum(dis) - dis[-1] if len(dis) > 0 else 1
            
            for j in range(self.num_class):
                if j in null_class:
                    pred_dis.append(0)
                else:
                    if m < len(dis) - 1:
                        weight = (dis[m] + dis[-1]) / (sum_value + dis[-1] * (len(dis) - 1)) if sum_value > 0 else 0
                        pred_dis.append(weight)
                        m += 1
                    else:
                        pred_dis.append(0)
            
            predicted_dis[client_id] = pred_dis
        
        return predicted_dis

    def _class_remove(self, delta: np.ndarray) -> List[int]:
        """
        Identify classes that are likely not present in the client's data.
        
        Args:
            delta: Flattened classifier weight gradient
            
        Returns:
            List of class indices that appear to have no data
        """
        null_class = []
        param_num = len(delta) // self.num_class
        
        for i in range(self.num_class):
            flag = False
            for j in range(param_num):
                if delta[i * param_num + j] < 0:
                    flag = True
                    break
            if not flag:
                null_class.append(i)
        
        return null_class

    def _gradient_base_construction(self, null_class: List[int]) -> List[np.ndarray]:
        """
        Generate shadow gradients for classes not in null_class.
        
        Args:
            null_class: List of class indices to exclude
            
        Returns:
            List of shadow gradient arrays
        """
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
        
        # Add global gradient (all classes combined)
        if global_index:
            gradient = self.shadow_train(self.load_shadow_data(global_index))
            for name, p in gradient.items():
                if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    shadow_delta.append(torch.flatten(p.detach().cpu()).numpy())
        
        return shadow_delta

    def _cleas_decomposition(
        self,
        shadow_delta: List[np.ndarray],
        target_delta: np.ndarray
    ) -> np.ndarray:
        """
        Decompose target gradient using shadow gradients via gradient descent.
        
        Args:
            shadow_delta: List of reference gradients
            target_delta: Target gradient to decompose
            
        Returns:
            Weight array representing contribution of each shadow gradient
        """
        if len(shadow_delta) == 0:
            return np.array([])
        
        weight = np.full(len(shadow_delta), 0.5)
        
        # Determine magnitude scaling based on dataset
        if self.args.dataset in ["agnews", "gtsrb", "cifar10"]:
            magnitude = 10
        elif self.args.dataset == "food101":
            magnitude = 100
        else:
            magnitude = 100
        
        target_delta = np.array(target_delta) * magnitude
        shadow_delta = np.array(shadow_delta).T * magnitude
        
        # Gradient descent optimization
        epoch = 1000
        learning_rate = 1e-2
        
        for i in range(epoch):
            pred = shadow_delta @ weight
            error = pred - target_delta
            loss = np.mean(error ** 2)
            
            gradient = shadow_delta.T @ error
            weight -= learning_rate * gradient
            weight = np.maximum(weight, 0)  # Non-negative constraint
            
            if i > 500:
                learning_rate = 1e-3
        
        return weight

    def _attack_new_way(
        self,
        shadow_delta_list: List[np.ndarray],
        delta_cache: List[OrderedDict],
        selected_clients: List[int]
    ) -> List[List[float]]:
        """
        New Way attack: NNLS + SGD optimization based distribution inference.
        
        This method combines initial weight estimation using gradient ratios,
        NNLS solving, and SGD refinement with MSE loss for accurate distribution
        inference from client gradients.
        
        Args:
            shadow_delta_list: Reference gradient arrays for each class, 
                               shape [num_class][flattened_gradient]
            delta_cache: Client gradient deltas (OrderedDict for each client)
            selected_clients: List of participating client IDs
            
        Returns:
            Predicted distributions for each client (NNLS-based)
        """
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        
        # Reshape shadow_delta_list to [num_class][num_class][input_dim]
        # Each class's gradient is reshaped to (num_class, -1)
        delta_list = []
        for shadow_grad in shadow_delta_list:
            reshaped = shadow_grad.reshape(self.num_class, -1)
            delta_list.append(reshaped)
        
        for i, client_id in enumerate(selected_clients):
            delta = delta_cache[i]
            
            # Extract target classifier weight gradient
            target_delta = None
            for name, param in delta.items():
                if 'classifier.weight' in name or (self.args.dataset == "food101" and "fc.weight" in name):
                    target_delta = param.detach().cpu().numpy()
                    break
            
            if target_delta is None:
                continue
            
            target_delta = target_delta.reshape(self.num_class, -1)
            
            # Step 2: Build equation system V @ weights = y
            equations = []
            y = []
            
            input_dim = delta_list[0].shape[1] if len(delta_list) > 0 else 0
            for dim_i in range(input_dim):
                for class_j in range(self.num_class):
                    w = []
                    for class_k in range(self.num_class):
                        w.append(delta_list[class_k][class_j][dim_i])
                    equations.append(w)
                    y.append(target_delta[class_j][dim_i])
            
            if not equations:
                continue
            
            # NNLS solution
            V = torch.from_numpy(np.array(equations))
            y = torch.from_numpy(np.array(y))
            V = V.to(torch.float32)
            y = y.to(torch.float32)
            
            nnls_tmp, norm = nnls(V, y)
            rel = nnls_tmp.tolist()
            sum_rel = sum(rel)
            if sum_rel > 0:
                nnls_rel = [value / sum_rel for value in rel]
            else:
                nnls_rel = [0.0] * self.num_class
            
            predicted_dis[client_id] = nnls_rel
        
        return predicted_dis

    def _log_attack_performance(
        self,
        method_name: str,
        predicted_dis: List[List[float]],
        selected_clients: List[int]
    ) -> Dict[str, float]:
        """
        Log attack performance metrics (KL divergence, L1 distance, etc.).
        
        Args:
            method_name: Name of the attack method
            predicted_dis: Predicted distributions
            selected_clients: List of client IDs
        """
        kl_distances = []
        L1_distances = []
        wass_distances = []
        js_distances = []
        
        for client_id in selected_clients:
            if client_id >= len(predicted_dis) or not predicted_dis[client_id]:
                continue
            
            predicted = np.array(predicted_dis[client_id])
            real = np.array(self.client_distribution[client_id])
            
            # L1 distance
            L1 = np.linalg.norm(predicted - real, ord=1)
            L1_distances.append(L1)
            
            # Add small epsilon for KL divergence
            predicted_eps = predicted + 1e-4
            real_eps = real + 1e-4
            
            # KL divergence
            kl = stats.entropy(real_eps, predicted_eps)
            kl_distances.append(kl)
            
            # Wasserstein distance
            dis = list(range(self.num_class))
            wass = wasserstein_distance(dis, dis, real_eps, predicted_eps)
            wass_distances.append(wass)
            
            # JS divergence
            M = (predicted_eps + real_eps) / 2
            js = 0.5 * entropy(predicted_eps, M) + 0.5 * entropy(real_eps, M)
            js_distances.append(js)
        
        metrics: Dict[str, float] = {}
        n = len(selected_clients)
        if n > 0: 
            metrics = {
                "wasserstein": sum(wass_distances) / n,
                "kl": sum(kl_distances) / n,
                "js": sum(js_distances) / n,
                "l1": sum(L1_distances) / n,
            }
            self.logger.log(f"{method_name} Performance Metrics:")
            self.logger.log(f"  - Wasserstein distance: {metrics['wasserstein']:.4f}")
            self.logger.log(f"  - KL divergence: {metrics['kl']:.4f}")
            self.logger.log(f"  - JS divergence: {metrics['js']:.4f}")
            self.logger.log(f"  - L1 distance: {metrics['l1']:.4f}")

        return metrics

    def _append_secure_rel(self) -> None:
        data_tag = self.args.dataset
        partition_tag = self.dataset_type
        defense_method = getattr(self.args, 'defense_synth_method', 'realsample')
        defense_enabled = getattr(self.args, 'client_defense', 0) != 0
        defense_tag = ""
        if defense_enabled:
            defense_tag = "_" + defense_method
        payload = {
            "dataset": data_tag,
            "partition": partition_tag,
            "defense_enabled": defense_enabled,
            "defense_method": defense_method if defense_enabled else "none",
            "passive": self._passive_attack_metrics,
            "passive_attack_overhead": self._passive_attack_overhead,
            "direct_attack_overhead": self._direct_attack_overhead,
        }
        output_path = _PROJECT_DIR / f"secure_rel_{data_tag}_{partition_tag}{defense_tag}.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


    def _random_guess_distributions(
        self,
        selected_clients: List[int],
        seed: int
    ) -> List[List[float]]:
        rng = np.random.default_rng(seed)
        predicted_dis: List[List[float]] = [[] for _ in range(self.client_num_in_total)]

        for client_id in selected_clients:
            guess = rng.random(self.num_class)
            total = float(np.sum(guess))
            if total > 0:
                guess = guess / total
            predicted_dis[client_id] = guess.tolist()

        return predicted_dis


if __name__ == "__main__":
    server = FedAvgSecAggServer()
    server.run()
