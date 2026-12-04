"""A small convolutional encoder with a shared-weight recurrent decision block."""

import torch
from torch import nn


class RecurrentVisualSearch(nn.Module):
    def __init__(self, hidden_size=64, max_steps=12):
        super().__init__()
        if hidden_size < 1 or max_steps < 1:
            raise ValueError("hidden_size and max_steps must be positive")
        self.max_steps = max_steps
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_size, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.input_projection = nn.Linear(hidden_size, hidden_size)
        self.recurrent = nn.GRUCell(hidden_size, hidden_size)
        self.readout = nn.Linear(hidden_size, 1)

    def forward(self, pixels):
        embedding = torch.relu(self.input_projection(self.encoder(pixels)))
        state = embedding.new_zeros(embedding.shape)
        step_logits = []
        for _ in range(self.max_steps):
            state = self.recurrent(embedding, state)
            step_logits.append(self.readout(state).squeeze(-1))
        return torch.stack(step_logits, dim=1)
