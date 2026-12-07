import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    x_mean = x.mean(-1, keepdim=True)
    x_var = x.var(-1, unbiased=False, keepdim=True)
    x_norm = (x - x_mean) / (x_var + eps) ** 0.5
    return gamma * x_norm + beta