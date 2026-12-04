"""
Variant 4: Bayesian (deep) ensemble of memory models.
K independently initialised members of any base memory class, with optional
online bootstrap. Default base: LSTMMDRNN (the original architecture).
"""
import math

import torch
import torch.nn as nn

from models.lstm_mdrnn import LSTMMDRNN
from models.ssm_mdrnn import SSMMDRNN
from models.lstm_diffusion import LSTMDiffusion
from models.ssm_diffusion import SSMDiffusion

BASES = {"lstm_mdrnn": LSTMMDRNN, "ssm_mdrnn": SSMMDRNN,
         "lstm_diffusion": LSTMDiffusion, "ssm_diffusion": SSMDiffusion}


class EnsembleMemory(nn.Module):
    """K independently initialised members (deep ensemble).

    The ensemble's predictive distribution is the uniform mixture of the
    members' predictive distributions, a Monte Carlo approximation of the
    Bayesian posterior predictive  p(z' | h) = E_{theta ~ p(theta | D)} p(z' | h, theta).
    With bootstrap=True each member weights each training sequence by a
    Poisson(1) draw (online bootstrap), so members see different resamples
    of the data. Member disagreement estimates epistemic uncertainty.
    """

    def __init__(self, latents, actions, hiddens, base="lstm_mdrnn", ensemble_size=5,
                 bootstrap=True, **base_kwargs):
        super().__init__()
        members = [BASES[base](latents, actions, hiddens, **base_kwargs) for _ in range(ensemble_size)]
        self.members = nn.ModuleList(members)
        self.bootstrap = bootstrap
        self.head = members[0].head  # for scale / is_likelihood

    def losses(self, actions, latents, rewards, terminals, next_latents, include_reward):
        out = {}
        for m in self.members:
            el = m.element_losses(actions, latents, rewards, terminals, next_latents, include_reward)
            if self.training and self.bootstrap:
                w = torch.poisson(torch.ones(actions.size(1), device=actions.device))  # (B,)
                red = {k: (v.mean(0) * w).sum() / w.sum().clamp(min=1.0) for k, v in el.items()}
            else:
                red = {k: v.mean() for k, v in el.items()}
            for k, v in red.items():
                out[k] = out.get(k, 0) + v
        K = len(self.members)
        # optimise the sum (each member gets its own gradient), report member averages
        return dict(loss=out["loss"], head=out["head"] / K, bce=out["bce"] / K,
                    mse=out["mse"] / K, member_loss=out["loss"] / K)

    @torch.no_grad()
    def sample_seq(self, actions, latents, n_samples=1, tau=1.0, return_members=False):
        per = torch.stack([m.sample_seq(actions, latents, n_samples, tau) for m in self.members])  # (K,n,N,L)
        K, n, N, L = per.shape
        pick = torch.randint(0, K, (n, N), device=per.device)
        mix = per.gather(0, pick[None, ..., None].expand(1, n, N, L))[0]
        return (mix, per) if return_members else mix

    @torch.no_grad()
    def log_prob_seq(self, actions, latents, next_latents):
        lps = [m.log_prob_seq(actions, latents, next_latents) for m in self.members]
        if lps[0] is None:
            return None
        return torch.logsumexp(torch.stack(lps), 0) - math.log(len(lps))

    # state = (mean features, [member states]); state[0] goes to the controller
    def initial_state(self, bsize, device):
        sts = [m.initial_state(bsize, device) for m in self.members]
        return (torch.stack([s[0] for s in sts]).mean(0), sts)

    def step(self, action, latent, state):
        sts = [m.step(action, latent, s) for m, s in zip(self.members, state[1])]
        return (torch.stack([s[0] for s in sts]).mean(0), sts)

    @torch.no_grad()
    def sample_next(self, state, tau=1.0, member=None):
        """member=None: a random member per call (posterior sampling);
        pass a fixed index to keep one member for a whole dream (as in PETS)."""
        k = torch.randint(len(self.members), ()).item() if member is None else member
        return self.members[k].sample_next(state[1][k], tau)

    def reward_done(self, state):
        rds = [m.reward_done(s) for m, s in zip(self.members, state[1])]
        return (torch.stack([r for r, _ in rds]).mean(0), torch.stack([d for _, d in rds]).mean(0))
