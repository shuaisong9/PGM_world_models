"""
Memoryless baseline: MDN head on an MLP of (z_t, a_t) only, no recurrence.
p(z_{t+1} | z_t, a_t) is a first-order Markov model in latent space, used by
experiment 3 to test whether the history h_t adds anything beyond z_t.
"""
import torch
import torch.nn as nn

from models.memory_blocks import WorldMemory, MDNHead


class MLPBackbone(nn.Module):
    def __init__(self, in_dim, hiddens, n_layers=2):
        super().__init__()
        self.hiddens = hiddens
        layers, d = [], in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hiddens), nn.SiLU()]
            d = hiddens
        self.net = nn.Sequential(*layers)

    def forward(self, x):            # (S, B, in) -> (S, B, H); each step independent
        return self.net(x)

    def initial_state(self, bsize, device):
        return (torch.zeros(bsize, self.hiddens, device=device),)

    def step(self, x, state):        # ignores the previous state
        return (self.net(x),)


class MLPMDN(WorldMemory):
    def __init__(self, latents, actions, hiddens, gaussians=5, mlp_layers=2):
        super().__init__(MLPBackbone(latents + actions, hiddens, mlp_layers),
                         MDNHead(hiddens, latents, gaussians))
