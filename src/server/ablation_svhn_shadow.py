import argparse
import json
import sys
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from path import Path
from rich.console import Console
from scipy.optimize import nnls
from scipy.stats import entropy, wasserstein_distance
from torch.optim import SGD
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Normalize

_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)

from data.utils.constants import MEAN, STD
from data.utils.datasets import DATASETS
from src.config.models import LeNet5
from src.config.utils import fix_random_seed, trainable_params


def get_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SVHN ablation following fedavg_secagg training/attack workflow"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--server_cuda", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--global_epoch", type=int, default=50)
    parser.add_argument("--local_epoch", type=int, default=1)
    parser.add_argument("--pretrain_epochs", type=int, default=1)
    parser.add_argument("--local_lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--client_num", type=int, default=20)
    parser.add_argument("--join_ratio", type=float, default=0.5)
    parser.add_argument("--client_samples_per_client", type=int, default=200)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.5)
    parser.add_argument("--shadow_samples_per_class", type=int, default=200)
    parser.add_argument(
        "--output",
        type=str,
        default=str(_PROJECT_DIR / "result" / "svhn_fedavg_secagg_flow_ablation.json"),
    )
    return parser


def _snapshot_trainable_params(model: nn.Module) -> OrderedDict:
    out = OrderedDict()
    for name, param in model.named_parameters():
        if param.requires_grad:
            out[name] = param.detach().clone()
    return out


def _restore_trainable_params(model: nn.Module, params: OrderedDict, device: torch.device) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in params:
                param.data = params[name].to(device).clone()


def _train_local(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    local_epoch: int,
) -> None:
    model.train()
    for _ in range(local_epoch):
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            if len(x) <= 1:
                continue
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()


def _client_delta_from_global(
    model: nn.Module,
    global_params: OrderedDict,
    dataloader: DataLoader,
    device: torch.device,
    local_epoch: int,
    local_lr: float,
    weight_decay: float,
) -> OrderedDict:
    _restore_trainable_params(model, global_params, device)
    optimizer = SGD(
        trainable_params(model),
        lr=local_lr,
        momentum=0.0,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss().to(device)
    _train_local(model, dataloader, optimizer, criterion, device, local_epoch)

    delta = OrderedDict()
    for (name, p0), p1 in zip(global_params.items(), trainable_params(model)):
        delta[name] = p0.to(device) - p1
    return delta


def _aggregate(global_params: OrderedDict, delta_cache: List[OrderedDict], device: torch.device) -> Tuple[OrderedDict, OrderedDict]:
    next_global = OrderedDict()
    agg_delta = OrderedDict()
    for name, g_param in global_params.items():
        stacked = torch.stack([delta[name].to(device) for delta in delta_cache], dim=0)
        mean_delta = torch.mean(stacked, dim=0)
        agg_delta[name] = mean_delta
        next_global[name] = g_param.to(device) - mean_delta
    return next_global, agg_delta


def _extract_classifier_weight(delta: OrderedDict) -> np.ndarray:
    """Extract only classifier.weight (or fc.weight) from delta.

    Returns the weight as a numpy array of shape ``(out_features, in_features)``
    — i.e. ``(num_class, input_dim)`` for the last linear layer.
    Bias is intentionally excluded to match ``_attack_new_way`` in
    ``fedavg_secagg.py``.
    """
    for name, param in delta.items():
        if "classifier.weight" in name or "fc.weight" in name:
            return param.detach().cpu().numpy()
    raise RuntimeError("No classifier.weight / fc.weight found in delta.")


def _build_class_indices(targets: torch.Tensor, num_class: int) -> List[List[int]]:
    buckets = [[] for _ in range(num_class)]
    for idx, y in enumerate(targets.tolist()):
        buckets[int(y)].append(idx)
    return buckets


def _attack_nnls(
    shadow_weight_list: List[np.ndarray],
    target_weight: np.ndarray,
    num_class: int,
) -> np.ndarray:
    """NNLS-based distribution inference (mirrors ``_attack_new_way``).

    Args:
        shadow_weight_list: Per-class shadow classifier weights,
            each shape ``(num_class, input_dim)``.
        target_weight: Target client classifier weight,
            shape ``(num_class, input_dim)``.
        num_class: Number of classes.

    Returns:
        Predicted distribution as a normalised 1-D array of length *num_class*.
    """
    delta_list = [w.reshape(num_class, -1) for w in shadow_weight_list]
    target_delta = target_weight.reshape(num_class, -1)

    input_dim = delta_list[0].shape[1] if len(delta_list) > 0 else 0

    equations: List[List[float]] = []
    y_vals: List[float] = []
    for dim_i in range(input_dim):
        for class_j in range(num_class):
            row = [delta_list[class_k][class_j][dim_i] for class_k in range(num_class)]
            equations.append(row)
            y_vals.append(target_delta[class_j][dim_i])

    if not equations:
        return np.ones(num_class, dtype=np.float64) / num_class

    V = np.array(equations, dtype=np.float64)
    y_arr = np.array(y_vals, dtype=np.float64)
    nnls_coeff, _ = nnls(V, y_arr)

    s = float(np.sum(nnls_coeff))
    if s > 0:
        return nnls_coeff / s
    return np.ones(num_class, dtype=np.float64) / num_class


def _distribution_distance(pred: np.ndarray, real: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    real = np.asarray(real, dtype=np.float64)
    l1 = float(np.linalg.norm(pred - real, ord=1))
    l2 = float(np.linalg.norm(pred - real, ord=2))
    cosine_distance = float(
        1.0 - np.dot(pred, real) / ((np.linalg.norm(pred) + 1e-12) * (np.linalg.norm(real) + 1e-12))
    )

    eps = 1e-12
    pred_eps = pred + eps
    real_eps = real + eps
    pred_eps = pred_eps / np.sum(pred_eps)
    real_eps = real_eps / np.sum(real_eps)

    kl = float(entropy(real_eps, pred_eps))
    m = (pred_eps + real_eps) / 2.0
    js = float(0.5 * entropy(pred_eps, m) + 0.5 * entropy(real_eps, m))
    bins = np.arange(len(pred_eps), dtype=np.float64)
    wass = float(wasserstein_distance(bins, bins, real_eps, pred_eps))

    return {
        "l1": l1,
        "l2": l2,
        "cosine_distance": cosine_distance,
        "kl": kl,
        "js": js,
        "wasserstein": wass,
    }


def _avg_dict(items: List[Dict[str, float]]) -> Dict[str, float]:
    if len(items) == 0:
        return {
            "l1": 0.0,
            "l2": 0.0,
            "cosine_distance": 0.0,
            "kl": 0.0,
            "js": 0.0,
            "wasserstein": 0.0,
        }
    keys = list(items[0].keys())
    out = {}
    for k in keys:
        out[k] = float(np.mean([x[k] for x in items]))
    return out


def _make_client_distribution(client_num: int, num_class: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    return rng.dirichlet(np.full(num_class, alpha, dtype=np.float64), size=client_num)


def _sample_client_indices(
    class_pools: List[List[int]],
    dist: np.ndarray,
    sample_num: int,
    rng: np.random.Generator,
) -> List[int]:
    labels = rng.choice(np.arange(len(class_pools)), size=sample_num, p=dist)
    indices: List[int] = []
    for y in labels.tolist():
        pool = class_pools[int(y)]
        if len(pool) == 0:
            continue
        pick = int(rng.integers(0, len(pool)))
        indices.append(pool[pick])
    return indices


def _build_shadow_basis(
    model: nn.Module,
    global_params: OrderedDict,
    shadow_loaders: List[DataLoader],
    device: torch.device,
    local_epoch: int,
    local_lr: float,
    weight_decay: float,
) -> List[np.ndarray]:
    basis: List[np.ndarray] = []
    for loader in shadow_loaders:
        delta = _client_delta_from_global(
            model=model,
            global_params=global_params,
            dataloader=loader,
            device=device,
            local_epoch=local_epoch,
            local_lr=local_lr,
            weight_decay=weight_decay,
        )
        basis.append(_extract_classifier_weight(delta))
    return basis


def main() -> None:
    args = get_argparser().parse_args()
    logger = Console()
    fix_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if args.server_cuda and torch.cuda.is_available() else "cpu")
    logger.log(f"[SVHN-Flow] device={device}")

    dataset = DATASETS["svhn"](
        root=_PROJECT_DIR / "data" / "svhn",
        args=None,
        transform=Compose([Normalize(MEAN["svhn"], STD["svhn"])]),
        target_transform=None,
    )
    num_class = len(dataset.classes)
    logger.log(f"[SVHN-Flow] dataset=svhn, samples={len(dataset)}, classes={num_class}")

    class_indices = _build_class_indices(dataset.targets, num_class)
    shadow_loaders: List[DataLoader] = []
    client_class_pools: List[List[int]] = []
    pretrain_indices: List[int] = []

    for c in range(num_class):
        idxs = class_indices[c]
        if len(idxs) <= args.shadow_samples_per_class:
            raise ValueError(
                f"Class {c} has only {len(idxs)} samples, need > {args.shadow_samples_per_class}."
            )
        shadow_ids = idxs[: args.shadow_samples_per_class]
        remain_ids = idxs[args.shadow_samples_per_class :]
        pretrain_indices.extend(shadow_ids)
        shadow_loaders.append(DataLoader(Subset(dataset, shadow_ids), batch_size=args.batch_size, shuffle=True))
        client_class_pools.append(remain_ids)

    client_distributions = _make_client_distribution(
        client_num=args.client_num,
        num_class=num_class,
        alpha=args.dirichlet_alpha,
        rng=rng,
    )

    client_loaders: List[DataLoader] = []
    for client_id in range(args.client_num):
        sample_ids = _sample_client_indices(
            class_pools=client_class_pools,
            dist=client_distributions[client_id],
            sample_num=args.client_samples_per_client,
            rng=rng,
        )
        if len(sample_ids) == 0:
            raise ValueError(f"Client {client_id} has no sampled data.")
        client_loaders.append(DataLoader(Subset(dataset, sample_ids), batch_size=args.batch_size, shuffle=True))

    model = LeNet5("svhn").to(device)
    logger.log("[SVHN-Flow] model=lenet5")

    if args.pretrain_epochs > 0:
        pretrain_loader = DataLoader(Subset(dataset, pretrain_indices), batch_size=args.batch_size, shuffle=True)
        pre_opt = SGD(trainable_params(model), args.local_lr, momentum=0.0, weight_decay=args.weight_decay)
        pre_criterion = nn.CrossEntropyLoss().to(device)
        _train_local(
            model=model,
            dataloader=pretrain_loader,
            optimizer=pre_opt,
            criterion=pre_criterion,
            device=device,
            local_epoch=args.pretrain_epochs,
        )
        logger.log(f"[SVHN-Flow] pretrain finished, epochs={args.pretrain_epochs}")

    global_params = _snapshot_trainable_params(model)

    passive_a_rows: List[List[int]] = []
    passive_b_rows: List[np.ndarray] = []
    passive_solved = False
    passive_round = -1
    passive_distance_nnls: List[Dict[str, float]] = []

    direct_distance_nnls: List[Dict[str, float]] = []

    join_num = max(1, int(args.client_num * args.join_ratio))

    for epoch in range(args.global_epoch):
        selected_clients = rng.choice(np.arange(args.client_num), size=join_num, replace=False).tolist()

        delta_cache: List[OrderedDict] = []
        for client_id in selected_clients:
            delta = _client_delta_from_global(
                model=model,
                global_params=global_params,
                dataloader=client_loaders[client_id],
                device=device,
                local_epoch=args.local_epoch,
                local_lr=args.local_lr,
                weight_decay=args.weight_decay,
            )
            delta_cache.append(delta)

        next_global_params, global_delta = _aggregate(global_params, delta_cache, device)

        shadow_basis = _build_shadow_basis(
            model=model,
            global_params=global_params,
            shadow_loaders=shadow_loaders,
            device=device,
            local_epoch=args.local_epoch,
            local_lr=args.local_lr,
            weight_decay=args.weight_decay,
        )

        for i, client_id in enumerate(selected_clients):
            client_weight = _extract_classifier_weight(delta_cache[i])
            pred = _attack_nnls(shadow_basis, client_weight, num_class)
            real = client_distributions[client_id]
            direct_distance_nnls.append(_distribution_distance(pred, real))

        row = [0 for _ in range(args.client_num)]
        for client_id in selected_clients:
            row[client_id] = 1

        rank_old = np.linalg.matrix_rank(np.array(passive_a_rows, dtype=np.float64)) if len(passive_a_rows) > 0 else 0
        tmp = list(passive_a_rows)
        tmp.append(row)
        rank_new = np.linalg.matrix_rank(np.array(tmp, dtype=np.float64))

        if rank_new > rank_old:
            passive_a_rows.append(row)
            passive_b_rows.append(_extract_classifier_weight(global_delta))

        if (not passive_solved) and rank_new >= args.client_num:
            passive_solved = True
            passive_round = epoch
            a = np.array(passive_a_rows, dtype=np.float64)
            b_flat = np.stack(
                [w.reshape(-1) for w in passive_b_rows], axis=0
            ).astype(np.float64)
            recovered_matrix, _, _, _ = np.linalg.lstsq(a, b_flat, rcond=None)

            for client_id in range(args.client_num):
                recovered_weight = recovered_matrix[client_id].reshape(num_class, -1)
                pred = _attack_nnls(shadow_basis, recovered_weight, num_class)
                real = client_distributions[client_id]
                passive_distance_nnls.append(_distribution_distance(pred, real))

        # global_params = next_global_params

    output = {
        "dataset": "svhn",
        "flow_reference": "fedavg_secagg.py",
        "attack_method": "new_way_nnls",
        "seed": args.seed,
        "global_epoch": args.global_epoch,
        "local_epoch": args.local_epoch,
        "pretrain_epochs": args.pretrain_epochs,
        "client_num": args.client_num,
        "join_ratio": args.join_ratio,
        "client_samples_per_client": args.client_samples_per_client,
        "dirichlet_alpha": args.dirichlet_alpha,
        "passive_solved": passive_solved,
        "passive_solved_round": passive_round,
        "passive_rank": int(np.linalg.matrix_rank(np.array(passive_a_rows, dtype=np.float64))) if len(passive_a_rows) > 0 else 0,
        "average_distance_direct_nnls": _avg_dict(direct_distance_nnls),
        "average_distance_passive_nnls": _avg_dict(passive_distance_nnls),
    }

    output_path = Path(args.output)
    output_path.parent.makedirs_p()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.log(f"[SVHN-Flow] output saved: {output_path}")
    logger.log("[SVHN-Flow] average direct NNLS distance:")
    logger.log(output["average_distance_direct_nnls"])
    logger.log("[SVHN-Flow] average passive NNLS distance:")
    logger.log(output["average_distance_passive_nnls"])


if __name__ == "__main__":
    main()
