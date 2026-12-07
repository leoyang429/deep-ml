import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    # TODO: training-mode batchnorm2d
    x_mean = torch.mean(x, (0, 2, 3), True)
    x_var = torch.var(x, (0, 2, 3), False, True)
    x_norm = (x - x_mean) / (x_var + eps) ** 0.5
    return gamma[None, :, None, None] * x_norm + beta[None, :, None, None]