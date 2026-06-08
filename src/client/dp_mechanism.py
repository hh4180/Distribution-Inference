import numpy as np
import torch

from src.client.tensorflow_privacy.compute_noise_from_budget_lib import compute_noise




# from tensorflow_privacy.compute_noise_from_budget_lib import compute_noise


def cal_sensitivity(lr, clip, dataset_size):
    return 2 * lr * clip / dataset_size


#     return 2 * lr * clip

def cal_sensitivity_MA(lr, clip, dataset_size):
    return lr * clip / dataset_size


# def Laplace(epsilon, sensitivity, size):
#     noise_scale = sensitivity / epsilon
#     return np.random.laplace(0, scale=noise_scale, size=size)

def Laplace(epsilon):
    return 1 / epsilon


def Gaussian_Simple(epsilon, delta):
    return np.sqrt(2 * np.log(1.25 / delta)) / epsilon


def Gaussian_MA(epsilon, delta, q, epoch):
    return compute_noise(1, q, epsilon, epoch, delta, 1e-5)

def clip_gradients(net, clipping, norm):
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
    
def add_noise(net, dp_mechanism, local_lr, clip, trainset_len, noise_scale, device):
    state_dict = net.state_dict()
    if dp_mechanism == 'Gaussian':
        sensitivity = cal_sensitivity(local_lr, clip, trainset_len)
    
        for k, v in state_dict.items():
            state_dict[k] += torch.from_numpy(np.random.normal(loc=0, scale=sensitivity * noise_scale,size=v.shape)).to(device)
    else:
        sensitivity = cal_sensitivity_MA(clip, trainset_len)
        for k, v in state_dict.items():
            state_dict[k] += torch.from_numpy(np.random.normal(loc=0, scale=sensitivity * noise_scale,size=v.shape)).to(device)
        
    net.load_state_dict(state_dict)

    
def calculate_noise_scale(dp_mechanism, dp_epsilon, delta, times, q=0.01):
    if dp_mechanism == 'Gaussian':
        epsilon_single_query = dp_epsilon / times
        delta_single_query = delta / times
        return Gaussian_Simple(epsilon=epsilon_single_query, delta=delta_single_query)
    else :
        return Gaussian_MA(epsilon=dp_epsilon, delta=delta, q=q, epoch=times)
