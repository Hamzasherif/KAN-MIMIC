import torch
from torch import nn
from kan import KAN


class PaperStyleKAN(nn.Module):
    """Single-layer KAN with the paper's learned scale and bias."""

    def __init__(self, input_dim, grid=5, k=3, seed=42, device="cpu"):
        super().__init__()
        self.kan = KAN(
            width=[input_dim, 1],
            grid=grid,
            k=k,
            seed=seed,
            device=device,
            save_act=False,
            auto_save=False,
            symbolic_enabled=False,
        )
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def update_grid(self, samples):
        self.kan.update_grid(samples)

    def forward(self, x):
        kan_output = self.kan(x)
        return self.scale * (kan_output + self.bias)
