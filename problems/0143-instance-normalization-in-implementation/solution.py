import numpy as np

def instance_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """
    Perform Instance Normalization over a 4D tensor X of shape (B, C, H, W).
    gamma: scale parameter of shape (C,)
    beta: shift parameter of shape (C,)
    epsilon: small value for numerical stability
    Returns: normalized array of same shape as X
    """
    # TODO: Implement Instance Normalization
    instance_mean = X.mean((2, 3), keepdims=True)
    instance_var = X.var((2, 3), keepdims=True)
    X = (X - instance_mean) / np.sqrt(instance_var + epsilon)
    X = gamma[None, :, None, None] * X + beta[None, :, None, None]
    return X