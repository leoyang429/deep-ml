import numpy as np

def group_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, num_groups: int, epsilon: float = 1e-5) -> np.ndarray:
    # Your code here
    B, C, H, W = X.shape
    assert C % num_groups == 0
    X = X.reshape(B, num_groups, -1, H, W)
    group_mean = X.mean((2, 3, 4), keepdims=True)
    group_var = X.var((2, 3, 4), keepdims=True)
    X = (X - group_mean) / np.sqrt(group_var + epsilon)
    X = X.reshape(B, C, H, W)
    return gamma * X + beta