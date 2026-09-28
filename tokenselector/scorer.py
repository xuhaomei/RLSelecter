import torch
import torch.nn as nn


class LinearScorer(nn.Module):
    def __init__(self, hidden_size, dtype=None, device=None):
        super().__init__()
        self.proj = nn.Linear(
            hidden_size, 1, bias=False, dtype=dtype, device=device
        )
        nn.init.normal_(self.proj.weight, std=0.001)

    def forward(self, hidden_states):
        return self.proj(hidden_states)


class MLPScorer(nn.Module):
    def __init__(self, hidden_size, mlp_hidden_size=1024, dtype=None, device=None):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_size, dtype=dtype, device=device),
            nn.GELU(),
            nn.Linear(mlp_hidden_size, 1, bias=False, dtype=dtype, device=device),
        )
        nn.init.normal_(self.net[-1].weight, std=0.001)

    def forward(self, hidden_states):
        return self.net(hidden_states)


class AttentionScorer(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dtype=None, device=None):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, dtype=dtype, device=device)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dtype=dtype,
            device=device,
        )
        self.proj = nn.Linear(
            hidden_size, 1, bias=False, dtype=dtype, device=device
        )
        nn.init.normal_(self.proj.weight, std=0.001)

    def forward(self, hidden_states):
        x = self.norm(hidden_states)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        return self.proj(attn_out)


class RandomScorer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden_states):
        return torch.randn(
            hidden_states.size(0),
            hidden_states.size(1),
            1,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

def build_token_scorer(
    scorer_type,
    hidden_size,
    dtype=None,
    device=None,
    mlp_hidden_size=1024,
    num_heads=8,
):
    if scorer_type == "linear":
        linear_scorer = nn.Linear(
            hidden_size, 1, bias=False, dtype=dtype, device=device
        )
        nn.init.normal_(linear_scorer.weight, std=0.001)
        return linear_scorer

    elif scorer_type == "mlp":
        return MLPScorer(
            hidden_size,
            mlp_hidden_size=mlp_hidden_size,
            dtype=dtype,
            device=device,
        )

    elif scorer_type == "attention":
        return AttentionScorer(
            hidden_size,
            num_heads=num_heads,
            dtype=dtype,
            device=device,
        )

    elif scorer_type == "random":
        return RandomScorer()

    else:
        raise ValueError(f"Unknown scorer_type: {scorer_type}")