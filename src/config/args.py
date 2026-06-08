from argparse import ArgumentParser

# Cause the value setting deficit with bool type arguments, all bool type arguments are expressed as int.
# Non-zero value for True; 0 for False.
def get_fedavg_argparser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="lenet5",
        choices=["lenet5", "2nn", "avgcnn", "mobile", "CNN", "lstm", "alexnet", "resnet", "text", "vggnet", "mcnn"],
        help="Model backbone FL used.",
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        choices=[
            "mnist",
            "cifar10",
            "cifar100",
            "synthetic",
            "femnist",
            "emnist",
            "fmnist",
            "celeba",
            "medmnistS",
            "medmnistA",
            "medmnistC",
            "covid19",
            "svhn",
            "usps",
            "tiny_imagenet",
            "cinic10",
            "imdb",
            "agnews",
            "fer2013",
            "food101",
        ],
        default="mnist",
    )
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument(
        "-jr",
        "--join_ratio",
        type=float,
        default=1,
        help="Ratio for (client each round) / (client num in total)",
    )
    parser.add_argument(
        "-ge",
        "--global_epoch",
        type=int,
        default=100,
        help="Global epoch, also called communication round.",
    )
    parser.add_argument(
        "-le",
        "--local_epoch",
        type=int,
        default=1,
        help="Local epoch for client local training.",
    )
    parser.add_argument(
        "-fe",
        "--finetune_epoch",
        type=int,
        default=0,
        help="Clients would fine-tune their model before test.",
    )
    parser.add_argument(
        "-tg",
        "--test_gap",
        type=int,
        default=5,
        help="Server performing test on all training clients(on their testset) after each `test_gap` global epoch.",
    )
    parser.add_argument(
        "-ee",
        "--eval_test",
        type=int,
        default=1,
        help="Non-zero value for performing evaluation on joined clients' testset before and after local training.",
    )
    parser.add_argument(
        "-er",
        "--eval_train",
        type=int,
        default=0,
        help="Non-zero value for performing evaluation on joined clients' trainset before and after local training.",
    )
    parser.add_argument(
        "-epsilon",
        "--dp_epsilon",
        type=float,
        default=0,
        help="Non-zero values as the privacy budget for differential privacy"
    )
    parser.add_argument(
        "-lr",
        "--local_lr",
        type=float,
        default=1e-2,
        help="Learning rate for client local training.",
    )
    parser.add_argument(
        "-mom",
        "--momentum",
        type=float,
        default=0.0,
        help="Momentum for client local opitimizer.",
    )
    parser.add_argument(
        "-wd",
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for client local optimizer.",
    )
    parser.add_argument(
        "-vg",
        "--verbose_gap",
        type=int,
        default=10,
        help="Joined clients performance would be shown after each verbose_gap global epoch.",
    )
    parser.add_argument(
        "-bs",
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for client local training.",
    )
    parser.add_argument(
        "--balance_batch",
        type=int,
        default=0,
        help="Non-zero value to insert fixed per-class samples into each training batch.",
    )
    parser.add_argument(
        "--balance_per_class",
        type=int,
        default=0,
        help="Number of samples per class to insert into each batch when balance_batch is enabled.",
    )
    parser.add_argument(
        "--server_cuda",
        type=int,
        default=1,
        help="Non-zero value indicates that tensors in server side are in gpu.",
    )
    parser.add_argument(
        "--client_cuda",
        type=int,
        default=1,
        help="Non-zero value indicates that tensors in client side are in gpu.",
    )
    parser.add_argument(
        "--visible",
        type=int,
        default=0,
        help="Non-zero value for using Visdom to monitor algorithm performance on localhost:8097.",
    )
    parser.add_argument(
        "-a",
        "--alpha",
        type=float,
        default=0,
        help="dirichlet",
    )
    parser.add_argument(
        "-c",
        "--classes",
        type=int,
        default=0,
        help="Num of classes that one client's data belong to.",
    )
    parser.add_argument(
        "-iid",
        "--iid",
        type=int,
        default=1,
        help="iid",
    )


    parser.add_argument(
        "--log",
        type=int,
        default=0,
        help="Non-zero value for saving algorithm running log in FL-bench/logs",
    )
    parser.add_argument(
        "--save_allstats",
        type=int,
        default=0,
        help="Non-zero value for saving all clients performance in every global epoch they joined.",
    )
    parser.add_argument(
        "--save_model",
        type=int,
        default=0,
        help="Non-zero value for saving trained model(s) after the whole FL procedure.",
    )
    # Secure Aggregation arguments
    parser.add_argument(
        "--secure_agg",
        type=int,
        default=0,
        help="Non-zero value to enable secure aggregation with pairwise masking.",
    )
    parser.add_argument(
        "--mask_scale",
        type=float,
        default=1e-3,
        help="Scale factor for secure aggregation masks (controls mask magnitude).",
    )
    parser.add_argument(
        "--client_defense",
        type=int,
        default=0,
        help="Non-zero value to enable client-side defense with synthetic class balancing.",
    )
    parser.add_argument(
        "--defense_samples_per_class",
        type=int,
        default=16,
        help="Max samples per class used to estimate class-wise update vectors.",
    )
    parser.add_argument(
        "--defense_local_steps",
        type=int,
        default=1,
        help="Local steps for class-wise update estimation.",
    )
    parser.add_argument(
        "--defense_max_synth",
        type=int,
        default=320,
        help="Max synthetic samples to add per round (32 per class for 10 classes).",
    )
    parser.add_argument(
        "--defense_pool_per_class",
        type=int,
        default=32,
        help="Pre-generated synthetic pool size per class.",
    )
    parser.add_argument(
        "--defense_synth_steps",
        type=int,
        default=50,
        help="Optimization steps for synthetic image generation.",
    )
    parser.add_argument(
        "--defense_synth_lr",
        type=float,
        default=0.1,
        help="Learning rate for synthetic image generation.",
    )
    parser.add_argument(
        "--defense_synth_reg",
        type=float,
        default=1e-4,
        help="Regularization weight for gradient inversion synthesis.",
    )
    parser.add_argument(
        "--defense_projection_threshold",
        type=float,
        default=0.0,
        help="Projection score threshold for accepting a class direction.",
    )
    parser.add_argument(
        "--defense_synth_method",
        type=str,
        default="realsample",
        choices=["realsample", "gradientsynth", "gradientsynth_noproj", "randomnoise"],
        help="Synthesis method: 'realsample' for real data oversampling, 'gradientsynth' for gradient-based synthesis with projection, 'gradientsynth_noproj' without projection, 'randomnoise' for pure random noise samples (ablation).",
    )
    return parser


def get_fedavgm_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--server_momentum", type=float, default=0.9)
    return parser


def get_fedprox_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--mu", type=float, default=1.0)
    return parser


def get_fedap_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument(
        "--version", type=str, choices=["original", "f", "d"], default="original"
    )
    parser.add_argument("--pretrain_ratio", type=float, default=0.3)
    parser.add_argument("--warmup_round", type=float, default=0.5)
    parser.add_argument("--model_momentum", type=float, default=0.5)
    return parser


def get_fedfomo_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--M", type=int, default=5)
    parser.add_argument("--valset_ratio", type=float, default=0.2)
    return parser


def get_perfedavg_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--version", choices=["fo", "hf"], default="fo")
    parser.add_argument("--beta", type=float, default=1e-3)
    parser.add_argument("--delta", type=float, default=1e-3)
    return parser


def get_pfedme_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lamda", type=float, default=15)
    parser.add_argument("--pers_lr", type=float, default=0.01)
    parser.add_argument("--mu", type=float, default=1e-3)
    parser.add_argument("--k", type=int, default=5)
    return parser


def get_fedrep_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--train_body_epoch", type=int, default=1)
    return parser


def get_moon_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=5)
    return parser


def get_scaffold_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--global_lr", type=float, default=1.0)
    return parser


def get_pfedla_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--hn_lr", type=float, default=5e-3)
    parser.add_argument("--hn_momentum", type=float, default=0.0)
    parser.add_argument("--embedding_dim", type=int, default=100)
    parser.add_argument("--hidden_dim", type=int, default=100)
    return parser


def get_pfedhn_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument(
        "--version", type=str, choices=["pfedhn", "pfedhn_pc"], default="pfedhn"
    )
    parser.add_argument("--embed_dim", type=int, default=-1)
    parser.add_argument("--hn_lr", type=float, default=1e-2)
    parser.add_argument("--embed_lr", type=float, default=None)
    parser.add_argument("--hn_momentum", type=float, default=0.9)
    parser.add_argument("--hn_weight_decay", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=100)
    parser.add_argument("--hidden_num", type=int, default=3)
    parser.add_argument("--norm_clip", type=int, default=50)
    return parser


def get_fedlc_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--tau", type=float, default=1.0)
    return parser


def get_cfl_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--eps_1", type=float, default=0.4)
    parser.add_argument("--eps_2", type=float, default=1.6)
    parser.add_argument("--min_cluster_size", type=int, default=2)
    parser.add_argument("--start_clustering_round", type=int, default=20)
    return parser


def get_feddyn_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--alpha", type=float, default=0.01)
    return parser


def get_apfl_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--adaptive_alpha", type=int, default=1)
    return parser


def get_lgfedavg_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--num_global_layers", type=int, default=1)
    return parser


def get_knnper_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--capacity", type=int, default=500)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--k", type=int, default=5)
    return parser


def get_ditto_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--pers_epoch", type=int, default=1)
    parser.add_argument("--lamda", type=float, default=1)
    return parser


def get_fedmd_argparser() -> ArgumentParser:
    parser = get_fedavg_argparser()
    parser.add_argument("--digest_epoch", type=int, default=1)
    parser.add_argument("--public_dataset", type=str, default="mnist")
    parser.add_argument("--public_batch_size", type=int, default=32)
    parser.add_argument("--public_batch_num", type=int, default=5)
    return parser
