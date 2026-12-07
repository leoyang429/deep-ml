import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    # TODO: implement inverted dropout
    if training:
        mask = torch.empty(x.shape).bernoulli_(p=1-p)
        return x * mask / (1 - p)
    else:
        return x
