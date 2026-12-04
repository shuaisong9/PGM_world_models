"""
Shared building blocks for the alternative memory models (M).

    LSTMBackbone, MambaBackbone (selective SSM, pure PyTorch)  -> features h_t
    MDNHead, DiffusionHead                                     -> p(z_{t+1} | h_t)
    WorldMemory = backbone + head + reward/done head

Conventions: sequences are time-major (SEQ_LEN, BSIZE, dim) like the original
MDRNN. A recurrent state is a tuple whose first element is the feature vector
(BSIZE, hiddens), so state[0] can replace hidden[0] from MDRNNCell.
This file does not modify or import models/mdrnn.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMBackbone(nn.Module):
    """Same recurrent core as the original MDRNN."""

    def __init__(self, in_dim, hiddens):
        super().__init__()
        self.hiddens = hiddens
        self.rnn = nn.LSTM(in_dim, hiddens)

    def forward(self, x):
        out, _ = self.rnn(x)
        return out

    def initial_state(self, bsize, device):
        z = torch.zeros(bsize, self.hiddens, device=device)
        return (z, z.clone())

    def step(self, x, state):
        h, c = state
        out, (h, c) = self.rnn(x.unsqueeze(0), (h.unsqueeze(0), c.unsqueeze(0)))
        return (h[0], c[0])


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaMixer(nn.Module):
    """Selective SSM block (Gu & Dao, 2023), written in plain PyTorch.

    Continuous-time linear state space  h' = A h + B(x) x,  y = C(x) h + D x,
    discretised with an input-dependent step size delta(x) (zero-order hold).
    With A, B, C fixed this is the noiseless linear-Gaussian SSM of the Kalman
    filter lecture; making delta, B, C depend on the input is what makes it
    "selective". The scan is a Python loop over time, which is cheap for
    SEQ_LEN = 32 and needs no custom CUDA kernels.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner = d_inner = expand * d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.dt_rank = dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner,
                                padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        # S4D-real initialisation of A, and dt initialised in [1e-3, 1e-1]
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        dt = torch.exp(torch.rand(d_inner) * (math.log(1e-1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

    def _ssm_params(self, x):
        delta, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta))
        return delta, Bm, Cm

    def forward(self, x):
        """x: (B, S, d_model) -> (B, S, d_model)"""
        S = x.size(1)
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.conv1d(x.transpose(1, 2))[..., :S].transpose(1, 2)
        x = F.silu(x)

        A = -torch.exp(self.A_log)                                  # (d_in, n)
        delta, Bm, Cm = self._ssm_params(x)                         # (B,S,d_in), (B,S,n), (B,S,n)
        dA = torch.exp(delta.unsqueeze(-1) * A)                     # (B,S,d_in,n)
        dBx = delta.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
        h = x.new_zeros(x.size(0), self.d_inner, self.d_state)
        ys = []
        for t in range(S):
            h = dA[:, t] * h + dBx[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + x * self.D
        return self.out_proj(y * F.silu(z))

    def initial_state(self, bsize, device):
        return (torch.zeros(bsize, self.d_inner, self.d_conv - 1, device=device),
                torch.zeros(bsize, self.d_inner, self.d_state, device=device))

    def step(self, x, state):
        """x: (B, d_model) -> (y (B, d_model), new_state). Matches forward()."""
        conv_state, h = state
        x, z = self.in_proj(x).chunk(2, dim=-1)
        conv_in = torch.cat([conv_state, x.unsqueeze(-1)], dim=-1)  # (B, d_in, d_conv)
        x = (conv_in * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias
        x = F.silu(x)

        A = -torch.exp(self.A_log)
        delta, Bm, Cm = self._ssm_params(x)
        h = torch.exp(delta.unsqueeze(-1) * A) * h + delta.unsqueeze(-1) * Bm.unsqueeze(1) * x.unsqueeze(-1)
        y = (h * Cm.unsqueeze(1)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z)), (conv_in[..., 1:], h)


class MambaBackbone(nn.Module):
    """Input projection, a stack of pre-norm residual Mamba blocks, final norm."""

    def __init__(self, in_dim, hiddens, n_layers=2, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.hiddens = hiddens
        self.inp = nn.Linear(in_dim, hiddens)
        self.norms = nn.ModuleList([RMSNorm(hiddens) for _ in range(n_layers)])
        self.mixers = nn.ModuleList([MambaMixer(hiddens, d_state, d_conv, expand)
                                     for _ in range(n_layers)])
        self.norm_f = RMSNorm(hiddens)

    def forward(self, x):
        x = self.inp(x.transpose(0, 1))                 # (B, S, H)
        for norm, mixer in zip(self.norms, self.mixers):
            x = x + mixer(norm(x))
        return self.norm_f(x).transpose(0, 1)           # (S, B, H)

    def initial_state(self, bsize, device):
        feat = torch.zeros(bsize, self.hiddens, device=device)
        return (feat, [m.initial_state(bsize, device) for m in self.mixers])

    def step(self, x, state):
        _, layer_states = state
        x = self.inp(x)
        new_states = []
        for norm, mixer, st in zip(self.norms, self.mixers, layer_states):
            y, st = mixer.step(norm(x), st)
            x = x + y
            new_states.append(st)
        return (self.norm_f(x), new_states)


# =============================================================================
# Heads: features (N, H) -> distribution over z_{t+1} (N, L)
# =============================================================================
class MDNHead(nn.Module):
    """Mixture of diagonal Gaussians, as in the original MDRNN."""

    is_likelihood = True

    def __init__(self, hiddens, latents, gaussians=5):
        super().__init__()
        self.latents, self.gaussians = latents, gaussians
        self.linear = nn.Linear(hiddens, (2 * latents + 1) * gaussians)

    def params(self, h):
        G, L = self.gaussians, self.latents
        out = self.linear(h)
        mus = out[:, :G * L].view(-1, G, L)
        sigmas = torch.exp(out[:, G * L:2 * G * L]).view(-1, G, L)
        logpi = F.log_softmax(out[:, 2 * G * L:], dim=-1)
        return mus, sigmas, logpi

    def log_prob(self, h, x):
        """log p(x | h), summed over latent dims. (N,)"""
        mus, sigmas, logpi = self.params(h)
        comp = torch.distributions.Normal(mus, sigmas).log_prob(x.unsqueeze(1)).sum(-1)
        return torch.logsumexp(logpi + comp, dim=-1)

    def loss(self, h, x):
        """Per-element training loss (N,): total NLL, like the original gmm_loss."""
        return -self.log_prob(h, x)

    def scale(self, include_reward):
        # same normalisation as the original: (gmm + bce [+ mse]) / (LSIZE + 1 [+ 1])
        return self.latents + (2 if include_reward else 1)

    @torch.no_grad()
    def sample(self, h, n_samples=1, tau=1.0):
        """(n_samples, N, L). Temperature as in Ha & Schmidhuber."""
        mus, sigmas, logpi = self.params(h)
        k = torch.distributions.Categorical(logits=logpi / tau).sample((n_samples,))  # (n, N)
        idx = k[..., None, None].expand(-1, -1, 1, self.latents)
        mu = mus.unsqueeze(0).expand(n_samples, -1, -1, -1).gather(2, idx).squeeze(2)
        sg = sigmas.unsqueeze(0).expand(n_samples, -1, -1, -1).gather(2, idx).squeeze(2)
        return mu + sg * math.sqrt(tau) * torch.randn_like(mu)


def _timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _ResMLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 2 * dim)
        self.fc2 = nn.Linear(2 * dim, dim)

    def forward(self, x):
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class DiffusionHead(nn.Module):
    """Conditional denoising diffusion model over z_{t+1} given the features.

    Forward process q(x_k | x_0) = N(sqrt(abar_k) x_0, (1 - abar_k) I) with a
    cosine schedule; the denoiser predicts the noise eps (Ho et al., 2020).
    The eps-MSE is a reweighted ELBO of this latent-variable Markov chain.
    Sampling uses deterministic DDIM with `sample_steps` steps. Temperature
    scales the initial noise, the analogue of tau for the MDN.
    """

    is_likelihood = False

    def __init__(self, hiddens, latents, width=512, n_blocks=4, T=100, sample_steps=20):
        super().__init__()
        self.latents, self.T, self.sample_steps = latents, T, sample_steps
        self.inp = nn.Linear(latents, width)
        self.cond = nn.Linear(hiddens, width)
        self.temb = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([_ResMLPBlock(width) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, latents)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = (f / f[0]).clamp(min=1e-5)
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.register_buffer("abar", torch.cumprod(1 - betas, 0).float())  # index k <-> step k+1

    def eps(self, x_k, k, h):
        z = self.inp(x_k) + self.cond(h) + self.temb(_timestep_embedding(k, 128))
        for blk in self.blocks:
            z = blk(z)
        return self.out(F.silu(self.out_norm(z)))

    def loss(self, h, x0):
        """Per-element eps-prediction MSE (N,), averaged over latent dims."""
        k = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        ab = self.abar[k].unsqueeze(-1)
        noise = torch.randn_like(x0)
        x_k = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        return (self.eps(x_k, k, h) - noise).pow(2).mean(-1)

    def scale(self, include_reward):
        return 1.0

    @torch.no_grad()
    def sample(self, h, n_samples=1, tau=1.0):
        N = h.size(0)
        hh = h.unsqueeze(0).expand(n_samples, -1, -1).reshape(n_samples * N, -1)
        x = torch.randn(n_samples * N, self.latents, device=h.device) * math.sqrt(tau)
        ks = torch.linspace(self.T - 1, 0, self.sample_steps, device=h.device).round().long()
        for i, k in enumerate(ks):
            ab = self.abar[k]
            ab_prev = self.abar[ks[i + 1]] if i + 1 < len(ks) else torch.ones((), device=h.device)
            e = self.eps(x, k.expand(x.size(0)), hh)
            x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-10, 10)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
        return x.view(n_samples, N, self.latents)


# =============================================================================
# Full memory model = backbone + head + reward/done head
# =============================================================================
class WorldMemory(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.aux = nn.Linear(backbone.hiddens, 2)  # reward, done logit

    # ---- training -----------------------------------------------------------
    def element_losses(self, actions, latents, rewards, terminals, next_latents, include_reward):
        """All inputs time-major (S, B, .). Returns per-element losses (S, B)."""
        S, B = actions.shape[:2]
        feats = self.backbone(torch.cat([actions, latents], dim=-1))
        flat = feats.reshape(S * B, -1)
        head = self.head.loss(flat, next_latents.reshape(S * B, -1)).view(S, B)
        rd = self.aux(feats)
        bce = F.binary_cross_entropy_with_logits(rd[..., 1], terminals, reduction="none")
        mse = F.mse_loss(rd[..., 0], rewards, reduction="none") if include_reward else torch.zeros_like(bce)
        loss = (head + bce + mse) / self.head.scale(include_reward)
        return dict(loss=loss, head=head, bce=bce, mse=mse)

    def losses(self, *args, **kwargs):
        return {k: v.mean() for k, v in self.element_losses(*args, **kwargs).items()}

    # ---- evaluation on sequences -------------------------------------------
    @torch.no_grad()
    def sample_seq(self, actions, latents, n_samples=1, tau=1.0):
        """Samples of z_{t+1} for every position: (n, S*B, L)."""
        feats = self.backbone(torch.cat([actions, latents], dim=-1))
        return self.head.sample(feats.reshape(-1, feats.size(-1)), n_samples, tau)

    @torch.no_grad()
    def log_prob_seq(self, actions, latents, next_latents):
        """log p(z_{t+1}) per position (S*B,), or None if the head has no density."""
        if not self.head.is_likelihood:
            return None
        feats = self.backbone(torch.cat([actions, latents], dim=-1))
        return self.head.log_prob(feats.reshape(-1, feats.size(-1)),
                                  next_latents.reshape(-1, next_latents.size(-1)))

    # ---- step-by-step use (controller, dreams) -----------------------------
    def initial_state(self, bsize, device):
        return self.backbone.initial_state(bsize, device)

    def step(self, action, latent, state):
        return self.backbone.step(torch.cat([action, latent], dim=-1), state)

    @torch.no_grad()
    def sample_next(self, state, tau=1.0):
        return self.head.sample(state[0], 1, tau)[0]

    def reward_done(self, state):
        rd = self.aux(state[0])
        return rd[:, 0], rd[:, 1]
