from __future__ import annotations

import time
from collections import OrderedDict
from copy import deepcopy
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader, Dataset, Subset


_IMAGE_DATASETS = {
    "mnist",
    "fmnist",
    "emnist",
    "cifar10",
    "cifar100",
    "svhn",
    "usps",
    "tiny_imagenet",
    "cinic10",
    "fer2013",
    "food101",
    "celeba",
    "medmnistS",
    "medmnistC",
    "medmnistA",
    "covid19",
}


class SyntheticBufferDataset(Dataset):
    def __init__(self, base_subset: Subset, synthetic_samples: List[Tuple[torch.Tensor, int]]):
        self.base_subset = base_subset
        self.synthetic_samples = synthetic_samples

    def __len__(self) -> int:
        return len(self.base_subset) + len(self.synthetic_samples)

    def __getitem__(self, idx: int):
        if idx < len(self.base_subset):
            return self.base_subset[idx]
        synth_idx = idx - len(self.base_subset)
        sample, label = self.synthetic_samples[synth_idx]
        if not torch.is_tensor(sample):
            sample = torch.as_tensor(sample)
        if not torch.is_tensor(label):
            label = torch.tensor(label, dtype=torch.long)
        return sample, label


class ClientDefense:
    def __init__(
        self,
        args,
        device: torch.device,
        logger,
        dataset_name: str,
        num_classes: int,
    ) -> None:
        self.enabled = getattr(args, "client_defense", 0) != 0
        self.device = device
        self.logger = logger
        self.dataset_name = dataset_name
        self.num_classes = num_classes

        self.samples_per_class = getattr(args, "defense_samples_per_class", 16)
        self.local_steps = getattr(args, "defense_local_steps", 1)
        self.max_synth_per_round = getattr(args, "defense_max_synth", 32)
        self.synth_steps = getattr(args, "defense_synth_steps", 50)
        self.synth_lr = getattr(args, "defense_synth_lr", 0.1)
        self.synth_reg = getattr(args, "defense_synth_reg", 1e-4)
        self.projection_threshold = getattr(args, "defense_projection_threshold", 0.0)
        self.pool_per_class = getattr(args, "defense_pool_per_class", 50)
        self.synth_method = getattr(args, "defense_synth_method", "realsample")

        self.synthetic_samples: List[Tuple[torch.Tensor, int]] = []
        self.synthetic_pool: Dict[int, List[torch.Tensor]] = {}
        self.image_shape: Tuple[int, ...] = ()

        self.cumulative_time = 0.0
        self.cumulative_synth_time = 0.0
        self.cumulative_synth_bytes = 0

    def build_train_dataset(self, base_subset: Subset) -> Dataset:
        if not self.enabled or not self._is_image_dataset():
            return base_subset
        if not self.synthetic_samples:
            return base_subset
        return SyntheticBufferDataset(base_subset, self.synthetic_samples)

    def update_after_round(
        self,
        model: torch.nn.Module,
        global_params: OrderedDict,
        local_delta: Optional[OrderedDict],
        dataset,
        train_indices: Iterable[int],
    ) -> int:
        if not self.enabled or not self._is_image_dataset():
            return 0
        train_indices = list(train_indices)
        if not train_indices:
            return 0

        self._maybe_set_image_shape(dataset, train_indices)
        if not self.image_shape:
            return 0

        if self.max_synth_per_round <= 0:
            return 0

        class_indices = self._collect_class_indices(dataset, train_indices)
        class_counts = {c: len(class_indices.get(c, [])) for c in range(self.num_classes)}
        target_count = max(class_counts.values()) if class_counts else 0
        if target_count == 0:
            return 0

        before_count = len(self.synthetic_samples)
        remaining_budget = self.max_synth_per_round

        t0 = time.perf_counter()

        if self.synth_method == "randomnoise":
            for class_id in range(self.num_classes):
                if remaining_budget <= 0:
                    break
                num_samples = min(self.max_synth_per_round // self.num_classes, remaining_budget)
                if num_samples <= 0:
                    continue
                t_synth = time.perf_counter()
                synth_samples = self._generate_random_noise_samples(
                    class_id=class_id,
                    num_samples=num_samples,
                )
                self.cumulative_synth_time += time.perf_counter() - t_synth
                self.synthetic_samples.extend(synth_samples)
                remaining_budget -= len(synth_samples)
        elif self.synth_method in ("gradientsynth", "gradientsynth_noproj") and local_delta is not None:
            if self.synth_method == "gradientsynth":
                class_updates = self._compute_class_update_vectors(
                    model=model,
                    global_params=global_params,
                    dataset=dataset,
                    class_indices=class_indices,
                )
                _, target_vectors = self._project_update(local_delta, class_updates)
            else:
                global_vec = self._extract_model_vector(local_delta).detach()
                target_vectors = {c: global_vec for c in range(self.num_classes)}

            max_per_class = self.max_synth_per_round // self.num_classes
            for class_id in range(self.num_classes):
                if remaining_budget <= 0:
                    break
                deficit = target_count - class_counts.get(class_id, 0)
                if deficit <= 0:
                    continue
                num_samples = min(deficit, max_per_class, remaining_budget)
                tv = target_vectors.get(class_id) if target_vectors else None
                if tv is None:
                    continue
                t_synth = time.perf_counter()
                synth_samples = self._synthesize_images_from_target_vector(
                    model=model,
                    class_id=class_id,
                    num_samples=num_samples,
                    target_vector=tv,
                )
                self.cumulative_synth_time += time.perf_counter() - t_synth
                self.synthetic_samples.extend(synth_samples)
                remaining_budget -= len(synth_samples)
        else:
            for class_id in range(self.num_classes):
                if remaining_budget <= 0:
                    break
                deficit = target_count - class_counts.get(class_id, 0)
                if deficit <= 0:
                    continue
                num_samples = min(deficit, remaining_budget)
                synth_samples = self.get_synthetic_images(class_id=class_id, num_samples=num_samples)
                self.synthetic_samples.extend(synth_samples)
                remaining_budget -= len(synth_samples)

        elapsed = time.perf_counter() - t0
        self.cumulative_time += elapsed

        added = len(self.synthetic_samples) - before_count
        if added > 0:
            bytes_per_sample = 1
            for s in self.image_shape:
                bytes_per_sample *= s
            bytes_per_sample *= 4
            self.cumulative_synth_bytes += added * bytes_per_sample
            self.logger.log(
                f"[ClientDefense] Added {added} synthetic samples (buffer={len(self.synthetic_samples)}, "
                f"round_time={elapsed:.3f}s, cumulative_time={self.cumulative_time:.3f}s, "
                f"synth_space={self.cumulative_synth_bytes / 1024:.1f}KB)"
            )
        return added

    def prepare_synthetic_pool(
        self,
        model: torch.nn.Module,
        global_params: OrderedDict,
        global_delta: Optional[OrderedDict],
        dataset,
        train_indices: Iterable[int],
    ) -> None:
        if not self.enabled or not self._is_image_dataset():
            return
        if self.pool_per_class <= 0:
            return
        train_indices = list(train_indices)
        if not train_indices:
            return

        t0 = time.perf_counter()

        if self.synth_method == "randomnoise":
            self._maybe_set_image_shape(dataset, train_indices)
            if not self.image_shape:
                return
            t_synth = time.perf_counter()
            self.synthetic_pool = self._build_random_noise_pool()
            self.cumulative_synth_time += time.perf_counter() - t_synth
        else:
            class_indices = self._collect_class_indices(dataset, train_indices)
            self.synthetic_pool = self._build_real_pool(dataset, class_indices)

        self.cumulative_time += time.perf_counter() - t0

    def get_synthetic_images(self, class_id: int, num_samples: int) -> List[Tuple[torch.Tensor, int]]:
        if num_samples <= 0:
            return []
        pool = self.synthetic_pool.get(class_id, [])
        if not pool:
            return []
        if len(pool) >= num_samples:
            indices = torch.randperm(len(pool))[:num_samples].tolist()
            return [(pool[idx], class_id) for idx in indices]

        samples = list(pool)
        remaining = num_samples - len(samples)
        if remaining > 0:
            indices = torch.randint(0, len(pool), (remaining,)).tolist()
            samples.extend(pool[idx] for idx in indices)
        return [(sample, class_id) for sample in samples]

    def _build_real_pool(
        self,
        dataset,
        class_indices: Dict[int, List[int]],
    ) -> Dict[int, List[torch.Tensor]]:
        real_pool: Dict[int, List[torch.Tensor]] = {}
        for class_id, indices in class_indices.items():
            if not indices:
                continue
            if len(indices) >= self.pool_per_class:
                selected = np.random.choice(indices, self.pool_per_class, replace=False).tolist()
            else:
                selected = np.random.choice(indices, self.pool_per_class, replace=True).tolist()
            samples: List[torch.Tensor] = []
            for idx in selected:
                sample, _ = dataset[idx]
                if not torch.is_tensor(sample):
                    sample = torch.as_tensor(sample)
                samples.append(sample)
            real_pool[class_id] = samples
        return real_pool

    def _build_random_noise_pool(self) -> Dict[int, List[torch.Tensor]]:
        noise_pool: Dict[int, List[torch.Tensor]] = {}
        for class_id in range(self.num_classes):
            samples: List[torch.Tensor] = []
            for _ in range(self.pool_per_class):
                x = torch.randn((1,) + self.image_shape)
                with torch.no_grad():
                    x.clamp_(0.0, 1.0)
                samples.append(x.squeeze(0))
            noise_pool[class_id] = samples
        return noise_pool

    def _synthesize_images_from_target_vector(
        self,
        model: torch.nn.Module,
        class_id: int,
        num_samples: int,
        target_vector: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, int]]:
        model.eval()
        image_shape = self.image_shape
        if not image_shape:
            return []
        synthesized: List[Tuple[torch.Tensor, int]] = []
        target_label = torch.tensor([class_id], device=self.device, dtype=torch.long)
        target_vector = target_vector.to(self.device)
        for sample_idx in range(num_samples):
            x = torch.randn((1,) + image_shape, device=self.device, requires_grad=True)
            optimizer = Adam([x], lr=self.synth_lr)
            for step_idx in range(self.synth_steps):
                optimizer.zero_grad()
                logits = model(x)
                loss_ce = F.cross_entropy(logits, target_label)
                grads = torch.autograd.grad(loss_ce, model.parameters(), create_graph=True)
                dummy_vec = torch.cat([g.view(-1) for g in grads], dim=0)
                loss_cos = 1 - F.cosine_similarity(
                    dummy_vec.unsqueeze(0), target_vector.unsqueeze(0)
                ).mean()
                loss_cos.backward()
                optimizer.step()
                with torch.no_grad():
                    x.clamp_(0.0, 1.0)
            synthesized.append((x.detach().cpu().squeeze(0), class_id))
        return synthesized

    def _generate_random_noise_samples(
        self,
        class_id: int,
        num_samples: int,
    ) -> List[Tuple[torch.Tensor, int]]:
        if not self.image_shape or num_samples <= 0:
            return []
        synthesized: List[Tuple[torch.Tensor, int]] = []
        for _ in range(num_samples):
            x = torch.randn((1,) + self.image_shape, device=self.device)
            with torch.no_grad():
                x.clamp_(0.0, 1.0)
            synthesized.append((x.detach().cpu().squeeze(0), class_id))
        return synthesized

    def _is_image_dataset(self) -> bool:
        return self.dataset_name in _IMAGE_DATASETS

    def _maybe_set_image_shape(self, dataset, train_indices: List[int]) -> None:
        if self.image_shape:
            return
        sample = dataset[train_indices[0]][0]
        if not torch.is_tensor(sample):
            sample = torch.as_tensor(sample)
        self.image_shape = tuple(sample.shape)

    def _collect_class_indices(self, dataset, train_indices: List[int]) -> Dict[int, List[int]]:
        class_indices: Dict[int, List[int]] = {c: [] for c in range(self.num_classes)}
        targets = getattr(dataset, "targets", None)
        if targets is None:
            for idx in train_indices:
                _, label = dataset[idx]
                class_indices[int(label)].append(idx)
            return class_indices

        for idx in train_indices:
            class_id = int(targets[idx])
            class_indices[class_id].append(idx)
        return class_indices

    def _compute_class_update_vectors(
        self,
        model: torch.nn.Module,
        global_params: OrderedDict,
        dataset,
        class_indices: Dict[int, List[int]],
    ) -> Dict[int, torch.Tensor]:
        class_updates: Dict[int, torch.Tensor] = {}
        for class_id, indices in class_indices.items():
            if not indices:
                continue
            subset_indices = indices[: self.samples_per_class]
            dataloader = DataLoader(Subset(dataset, subset_indices), batch_size=8, shuffle=True)

            class_model = deepcopy(model).to(self.device)
            class_model.train()

            with torch.no_grad():
                for (name, new_param), param in zip(global_params.items(), class_model.parameters()):
                    param.data = deepcopy(new_param)

            optimizer = SGD(
                class_model.parameters(),
                lr=0.1,
                momentum=0.0,
                weight_decay=0.0,
            )
            criterion = torch.nn.CrossEntropyLoss().to(self.device)

            steps = 0
            for x, y in dataloader:
                if len(x) <= 1:
                    continue
                x = x.to(self.device)
                y = y.to(self.device)
                optimizer.zero_grad()
                logits = class_model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                steps += 1
                if steps >= self.local_steps:
                    break

            trained_params = OrderedDict(
                (name, param.detach().clone())
                for name, param in class_model.named_parameters()
            )
            update_vec = self._extract_model_vector(global_params) - self._extract_model_vector(trained_params)
            class_updates[class_id] = update_vec

        return class_updates

    def _extract_model_vector(self, params: OrderedDict) -> torch.Tensor:
        vectors = []
        for _, param in params.items():
            vectors.append(param.view(-1))
        if not vectors:
            return torch.zeros(1, device=self.device)
        return torch.cat(vectors, dim=0).to(self.device)

    def _project_update(
        self,
        local_delta: OrderedDict,
        class_updates: Dict[int, torch.Tensor],
    ) -> Tuple[Optional[Dict[int, float]], Optional[Dict[int, torch.Tensor]]]:
        if not class_updates:
            return None, None
        local_vec = self._extract_model_vector(local_delta).detach()
        projection_scores: Dict[int, float] = {}
        projected_gradients: Dict[int, torch.Tensor] = {}
        for class_id, class_vec in class_updates.items():
            denom = torch.dot(class_vec, class_vec).item() + 1e-12
            score = torch.dot(local_vec, class_vec).item() / denom
            projection_scores[class_id] = score
            projected_gradients[class_id] = (class_vec * score).detach()
        return projection_scores, projected_gradients

    def _synthesize_class_images(
        self,
        model: torch.nn.Module,
        class_id: int,
        num_samples: int,
        projected_gradient: Optional[torch.Tensor],
    ) -> List[Tuple[torch.Tensor, int]]:
        model.eval()
        image_shape = self.image_shape
        if not image_shape or projected_gradient is None:
            return []
        projected_gradient = projected_gradient.to(self.device)
        synthesized: List[Tuple[torch.Tensor, int]] = []
        target = torch.tensor([class_id], device=self.device, dtype=torch.long)
        existing_indices = self._select_existing_indices(class_id, num_samples)
        for idx in existing_indices:
            base_x, _ = self.synthetic_samples[idx]
            if not torch.is_tensor(base_x):
                base_x = torch.as_tensor(base_x)
            x = (
                base_x.to(self.device)
                .unsqueeze(0)
                .clone()
                .detach()
                .requires_grad_(True)
            )
            optimizer = Adam([x], lr=self.synth_lr)
            for _ in range(self.synth_steps):
                optimizer.zero_grad()
                grad_vec = self._compute_model_grad_vector(model, x, target)
                loss_match = F.mse_loss(grad_vec, projected_gradient)
                loss_reg = self.synth_reg * torch.mean(x ** 2)
                loss = loss_match + loss_reg
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    x.clamp_(-3.0, 3.0)
            refined = x.detach().cpu().squeeze(0)
            self.synthetic_samples[idx] = (refined, class_id)

        remaining = num_samples - len(existing_indices)
        for _ in range(remaining):
            x = torch.randn((1,) + image_shape, device=self.device, requires_grad=True)
            optimizer = Adam([x], lr=self.synth_lr)
            for _ in range(self.synth_steps):
                optimizer.zero_grad()
                grad_vec = self._compute_model_grad_vector(model, x, target)
                loss_match = F.mse_loss(grad_vec, projected_gradient)
                loss_reg = self.synth_reg * torch.mean(x ** 2)
                loss = loss_match + loss_reg
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    x.clamp_(-3.0, 3.0)
            synthesized.append((x.detach().cpu().squeeze(0), class_id))
        return synthesized

    def _select_existing_indices(self, class_id: int, limit: int) -> List[int]:
        if limit <= 0:
            return []
        selected: List[int] = []
        for idx, (_, label) in enumerate(self.synthetic_samples):
            if int(label) == int(class_id):
                selected.append(idx)
                if len(selected) >= limit:
                    break
        return selected

    def _compute_model_grad_vector(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        logits = model(x)
        loss = F.cross_entropy(logits, target)
        params = self._get_model_parameters(model)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        return torch.cat([g.view(-1) for g in grads], dim=0)

    def _get_model_parameters(self, model: torch.nn.Module) -> List[torch.nn.Parameter]:
        return [param for param in model.parameters()]
