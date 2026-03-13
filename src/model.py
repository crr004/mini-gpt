import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MiniGPT(nn.Module):

    def __init__(self, vocab_size, embed_dim, context_length):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim
        )  # Token embedding layer.
        self.position_embedding = nn.Embedding(
            context_length, embed_dim
        )  # Position embedding layer.

    def forward(self, x):

        B, T = x.shape  # Batch size and sequence length.

        token_emb = self.token_embedding(x)  # (B, T, embed_dim).

        position_ids = torch.arange(T, device=x.device).unsqueeze(0)  # (1, T).
        position_emb = self.position_embedding(position_ids)  # (1, T, embed_dim).

        return token_emb + position_emb  # (B, T, embed_dim).


class SelfAttention(nn.Module):

    def __init__(self, embed_dim):

        super().__init__()

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        B, T, D = x.shape  # Batch size, sequence length, embedding dimension.

        Q = self.query(x)  # (B, T, D).
        K = self.key(x)  # (B, T, D).
        V = self.value(x)  # (B, T, D).

        # Compute attention scores.
        scores = Q @ K.transpose(-2, -1) / math.sqrt(D)  # (B, T, T).

        weights = F.softmax(scores, dim=-1)  # (B, T, T).

        return weights @ V  # (B, T, D).
