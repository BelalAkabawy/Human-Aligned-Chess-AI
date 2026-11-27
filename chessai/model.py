"""Player-conditioned, time-aware residual chess CNN."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .constants import ACTION_SIZE


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.b = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        return F.relu(x + self.bn2(self.b(F.relu(self.bn1(self.a(x))))))


class HumanChessModel(nn.Module):
    def __init__(self, num_players: int, blocks: int = 4, embedding_dim: int = 16,
                 use_time: bool = True, time_mean=None, time_std=None):
        super().__init__()
        if blocks < 1:
            raise ValueError("blocks must be >= 1")
        self.use_time = use_time
        self.num_players = num_players
        self.embedding_dim = embedding_dim
        self.stem = nn.Sequential(nn.Conv2d(18, 64, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU())
        self.blocks = nn.Sequential(*(ResidualBlock(64) for _ in range(blocks)))
        # Index 0 is reserved for unseen players; its embedding is always the population mean.
        self.player_embeddings = nn.Embedding(num_players + 1, embedding_dim)
        nn.init.normal_(self.player_embeddings.weight, mean=0, std=0.05)
        self.context = nn.Sequential(nn.Linear(embedding_dim + 4, 32), nn.ReLU(),
                                     nn.Linear(32, 16), nn.ReLU())
        # Spatial two-layer policy head: no global pooling; logits per origin and move type.
        self.policy = nn.Sequential(nn.Conv2d(80, 64, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(64, 73, 1))
        self.register_buffer("time_mean", torch.as_tensor(time_mean if time_mean is not None else [0.] * 4, dtype=torch.float32))
        self.register_buffer("time_std", torch.as_tensor(time_std if time_std is not None else [1.] * 4, dtype=torch.float32))

    def population_embedding(self):
        # Exclude unused row 0 from the mean.
        return self.player_embeddings.weight[1:].mean(dim=0)

    def forward(self, board, player, time, legal=None, embedding_override=None):
        batch_size = board.shape[0]
        board_features = self.blocks(self.stem(board.float()))
        if embedding_override is None:
            embedding = self.player_embeddings(player.clamp(min=0, max=self.num_players))
            unknown = (player == 0).unsqueeze(-1)
            embedding = torch.where(unknown, self.population_embedding().unsqueeze(0), embedding)
        else:
            embedding = embedding_override.unsqueeze(0).expand(batch_size, -1) if embedding_override.ndim == 1 else embedding_override
        time_z = (time.float() - self.time_mean) / self.time_std.clamp_min(1e-6)
        if not self.use_time:
            time_z = torch.zeros_like(time_z)
        context = self.context(torch.cat((embedding, time_z), dim=1))
        context = context[..., None, None].expand(-1, -1, 8, 8)
        logits = self.policy(torch.cat((board_features, context), dim=1))
        logits = logits.permute(0, 2, 3, 1).contiguous().view(batch_size, ACTION_SIZE)
        if legal is not None:
            if legal.shape != logits.shape or not bool(legal.any(dim=1).all()):
                raise ValueError("Legal mask must match action space and include at least one move per sample")
            logits = logits.masked_fill(~legal.bool(), -1e9)
        return logits
