import json
from argparse import Namespace
from collections import OrderedDict
from copy import deepcopy
from typing import Dict, List, Tuple
import numpy as np
import torch
import sys
from opacus import GradSampleModule
from path import Path
from rich.console import Console
from torch.optim import SGD, Adam
from torch.utils.data import DataLoader, Subset

_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)

from src.client.dp_mechanism import Gaussian_MA, Gaussian_Simple, cal_sensitivity, cal_sensitivity_MA
from src.config.utils import trainable_params
from src.config.models import DecoupledModel



class FedAvgClient:
    def __init__(self, model: DecoupledModel, args: Namespace, logger: Console, client_id: int, dataset, data_indices, vocab=None):
        self.delta = 1e-5
        self.sigma = None
        self.clip = 4
        self.dp_epsilon = args.dp_epsilon
        self.times = args.global_epoch * args.join_ratio * args.local_epoch
        self.q = 0.01
        self.dp_mechanism = 'Gaussian'
        self.dataset_type = ''
        self.train_idx = data_indices[client_id]["train"]
        self.test_idx = data_indices[client_id]["test"]

        if args.alpha != 0:  # Dirichlet(alpha)
            self.dataset_type = 'a='+str(args.alpha)
        elif args.classes != 0:  # randomly assign classes
            self.dataset_type = 'c=' + str(args.classes)
        else:
            self.dataset_type = 'iid'

        self.vocab = vocab
        self.privacy_engine = None
        self.args = args
        self.device = torch.device(
            "cuda" if self.args.client_cuda and torch.cuda.is_available() else "cpu"
        )
        self.client_id: int = client_id
        self.dataset = dataset
        self.data_indices = data_indices
        self.trainloader: DataLoader = None
        self.testloader: DataLoader = None
        self.trainset: Subset = None
        self.testset: Subset = None

        self.model = model.to(self.device)

        self.local_epoch = self.args.local_epoch
        self.local_lr = self.args.local_lr

        self.logger = logger
        
        if self.dp_epsilon == 0:
            self.add_dp = False
            self.criterion = torch.nn.CrossEntropyLoss().to(self.device)

        else:
            self.add_dp = True
            self.noise_scale = self.calculate_noise_scale()
            # self.criterion = torch.nn.CrossEntropyLoss(reduction='none').to(self.device)
            self.criterion = torch.nn.CrossEntropyLoss().to(self.device)
            self.model = GradSampleModule(self.model)
            
            if self.dp_mechanism != 'Gaussian':
                self.train_idx = np.random.choice(self.train_idx, int(self.q * len(self.train_idx)))


        if self.args.dataset == "agwnews" or self.args.dataset == "cifar10" :
            self.optimizer = Adam(
                trainable_params(self.model),
                self.local_lr,
                # self.args.momentum,
            )
        else:
            self.optimizer = SGD(
                trainable_params(self.model),
                self.local_lr,
                self.args.momentum,
                self.args.weight_decay,
            )

        # self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.9 )
        # self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=200)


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
            self.collate_batch = None
            
        self.load_dataset()
   
    def load_dataset(self):
        self.trainset = Subset(self.dataset, indices=self.train_idx)
        self.testset = Subset(self.dataset, indices=self.test_idx)
        self.trainloader = DataLoader(self.trainset, self.args.batch_size, collate_fn=self.collate_batch,shuffle=True)
        self.testloader = DataLoader(self.testset, self.args.batch_size, collate_fn=self.collate_batch,shuffle=True)




    def train_and_log(self, verbose=False):
        before = {"loss": 0, "correct": 0, "size": 1.0}
        after = {"loss": 0, "correct": 0, "size": 1.0}
        before = self.evaluate()
        if self.local_epoch > 0:
            self.fit()
            after = self.evaluate()
        if verbose:
            if len(self.trainset) > 0 and self.args.eval_train:
                self.logger.log(
                    "client [{}] (train)  [bold red]loss: {:.4f} -> {:.4f}   [bold blue]acc: {:.2f}% -> {:.2f}%".format(
                        self.client_id,
                        before["train"]["loss"] / before["train"]["size"],
                        after["train"]["loss"] / after["train"]["size"],
                        before["train"]["correct"] / before["train"]["size"] * 100.0,
                        after["train"]["correct"] / after["train"]["size"] * 100.0,
                    )
                )
            if len(self.testset) > 0 and self.args.eval_test:
                self.logger.log(
                    "client [{}] (test)  [bold red]loss: {:.4f} -> {:.4f}   [bold blue]acc: {:.2f}% -> {:.2f}%".format(
                        self.client_id,
                        before["test"]["loss"] / before["test"]["size"],
                        after["test"]["loss"] / after["test"]["size"],
                        before["test"]["correct"] / before["test"]["size"] * 100.0,
                        after["test"]["correct"] / after["test"]["size"] * 100.0,
                    )
                )

        eval_stats = {"before": before, "after": after}
        return eval_stats

    def set_parameters(self, new_parameters: Dict[str, torch.nn.Parameter]):
        self.model.load_state_dict(new_parameters, strict=False)

    def train(
        self,
        client_id: int,
        new_parameters: Dict[str, torch.nn.Parameter],
        return_diff=True,
        verbose=False,
    ) -> Tuple[List[torch.nn.Parameter], int, Dict]:
        self.client_id = client_id
        
                
        with torch.no_grad():
            for (name, new_param), param in zip(new_parameters.items(), self.model.parameters()):
                param.data = deepcopy(new_param)
        
        
        eval_stats = self.train_and_log(verbose=verbose)
        params = trainable_params(self.model)

        if return_diff:
            delta = OrderedDict()
            for (name, p0), p1 in zip(
                new_parameters.items(), self.model.parameters()

            ):
                delta[name] = p0.to(self.device) - p1
            return delta, len(self.trainset), eval_stats
        else:
            return (
                deepcopy(trainable_params(self.model)),
                len(self.trainset),
                eval_stats,
            )

    def fit(self):
        self.model.train()

        for _ in range(self.local_epoch):
            if self.add_dp:
                for x, y in self.trainloader:
                    # when the current batch size is 1, the batchNorm2d modules in the model would raise error.
                    # So the latent size 1 data batches are discarded.
                    if len(x) <= 1:
                        continue
                    if self.args.dataset != "agnews":
                        x, y = x.to(self.device), y.to(self.device)
                        
                    self.model.zero_grad()
                    logit = self.model(x)
                    # self.optimizer.zero_grad()
                    loss = self.criterion(logit, y)
                    loss.backward()
                    self.clip_gradients(self.model, self.clip, norm=2)
                    self.optimizer.step()
                    self.add_noise(self.model)
                
            else:
                for x, y in self.trainloader:
                    if self.args.dataset != "agnews":
                        x, y = x.to(self.device), y.to(self.device)
                    # print(f"数据范围 -> 最小值: {x.min().item():.4f}, 最大值: {x.max().item():.4f}")
                    if len(x) <= 1:
                        continue
                    logits = self.model(x)
                    loss = self.criterion(logits, y)
                    self.optimizer.zero_grad()
                    loss.backward()
                    

                    # for name, param in self.model.named_parameters():
                    #     if param.grad is not None:
                    #         print(f"{name}: {param.grad}")

                    self.optimizer.step()
            # self.scheduler.step()
            
    def clip_gradients(self, net, clipping, norm):
        grad_samples = [x.grad_sample for x in net.parameters()]
        # grad_samples = [torch.stack(g) if isinstance(g, list) else g for g in grad_samples]
        per_param_norms = [
            g.reshape(len(g), -1).norm(norm, dim=-1) for g in grad_samples
        ]
        per_sample_norms = torch.stack(per_param_norms, dim=1).norm(norm, dim=1)
        per_sample_clip_factor = (
            torch.div(clipping, (per_sample_norms + 1e-6))
        ).clamp(max=1.0)
        for grad in grad_samples:
            factor = per_sample_clip_factor.reshape(per_sample_clip_factor.shape + (1,) * (grad.dim() - 1))
            grad.detach().mul_(factor.to(grad.device))
        # average per sample gradient after clipping and set back gradient
        for param in net.parameters():
            param.grad = param.grad_sample.detach().mean(dim=0)
        
    def add_noise(self, net):
        state_dict = net.state_dict()
        if self.dp_mechanism == 'Gaussian':
            sensitivity = cal_sensitivity(self.local_lr, self.clip, len(self.data_indices[self.client_id]["train"]))
        
            for k, v in state_dict.items():
                state_dict[k] += torch.from_numpy(np.random.normal(loc=0, scale=sensitivity * self.noise_scale,size=v.shape)).to(self.device)
        else:
            sensitivity = cal_sensitivity_MA(self.clip, len(self.train_idx))
            for k, v in state_dict.items():
                state_dict[k] += torch.from_numpy(np.random.normal(loc=0, scale=sensitivity * self.noise_scale,size=v.shape)).to(self.device)
            
        net.load_state_dict(state_dict)
    def calculate_noise_scale(self):
        if self.dp_mechanism == 'Gaussian':
            epsilon_single_query = self.dp_epsilon / self.times
            delta_single_query = self.delta / self.times
            return Gaussian_Simple(epsilon=epsilon_single_query, delta=delta_single_query)
        else :
            return Gaussian_MA(epsilon=self.dp_epsilon, delta=self.delta, q=self.q, epoch=self.times)

    @torch.no_grad()
    def evaluate(self) -> Dict[str, Dict[str, float]]:
        self.model.eval()
        train_loss, test_loss = 0, 0
        train_correct, test_correct = 0, 0
        criterion = torch.nn.CrossEntropyLoss(reduction="sum")

        class_correct = list(0. for i in range(10))
        class_total = list(0. for i in range(10))

        with torch.no_grad():
            if len(self.testset) > 0 and self.args.eval_test:
                for x, y in self.testloader:
                    if len(x) <= 1:
                        continue
                    if self.args.dataset != "agnews":
                        x, y = x.to(self.device), y.to(self.device)
                    logits = self.model(x)
                    test_loss += criterion(logits, y).item()
                    pred = torch.argmax(logits, -1)
                    test_correct += (pred == y).sum().item()


            if len(self.trainset) > 0 and self.args.eval_train:
                for x, y in self.trainloader:
                    if len(x) <= 1:
                        continue
                    if self.args.dataset != "agnews":
                        x, y = x.to(self.device), y.to(self.device)
                    logits = self.model(x)
                    train_loss += criterion(logits, y).item()
                    pred = torch.argmax(logits, -1)
                    train_correct += (pred == y).sum().item()

        return {
            "train": {
                "loss": train_loss,
                "correct": train_correct,
                "size": float(max(len(self.trainset), 1)),
            },
            "test": {
                "loss": test_loss,
                "correct": test_correct,
                "size": float(max(len(self.testset), 1)),
            },
        }

    def test(
        self, client_id: int, new_parameters: Dict[str, torch.nn.Parameter]
    ):
        self.client_id = client_id
        self.set_parameters(new_parameters)

        before = {
            "train": {"loss": 0, "correct": 0, "size": 1.0},
            "test": {"loss": 0, "correct": 0, "size": 1.0},
        }
        after = deepcopy(before)

        before = self.evaluate()
        if self.args.finetune_epoch > 0:
            self.finetune()
            after = self.evaluate()
        return {"before": before, "after": after}

    def finetune(self):
        self.model.train()
        for _ in range(self.args.finetune_epoch):
            for x, y in self.trainloader:
                if len(x) <= 1:
                    continue

                if self.args.dataset != "agnews":
                    x, y = x.to(self.device), y.to(self.device)
                logit = self.model(x)
                loss = self.criterion(logit, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    def set_client_id(self, client_id: int):
        self.client_id = client_id

    def get_distribution(self,client_id: int):
        try:
            stats_path = _PROJECT_DIR / "data" / self.args.dataset / "all_stats_"+self.dataset_type+".json"
            with open(stats_path, "rb") as f:
                stats = json.load(f)
        except:
            raise FileNotFoundError(f"Please partition {self.args.dataset + self.dataset_type} first.")


        num = stats[str(client_id)]["x"]
        if self.args.dataset == "imdb":
            class_num = 2
        elif self.args.dataset == "agnews":
            class_num = 4
        elif self.args.dataset == "cifar100":
            class_num = 100
        elif self.args.dataset == "fer2013":
            class_num = 7
        elif self.args.dataset == "food101":
            class_num = 15
        else:
            class_num = 10

        rel = [0] * class_num

        for key, value in stats[str(client_id)]["y"].items():
            rel[int(key)] = value / num

        return rel

    def get_datasize(self, client_id: int):
        try:
            stats_path = _PROJECT_DIR / "data" / self.args.dataset / "all_stats"+self.args.type+".json"
            with open(stats_path, "rb") as f:
                stats = json.load(f)
        except:
            raise FileNotFoundError(f"Please partition {self.args.dataset} first.")

        num = stats[str(client_id)]["x"]


        return num
