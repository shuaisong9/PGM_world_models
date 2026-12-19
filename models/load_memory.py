"""Rebuild any memory model saved by the train_*.py scripts."""
import torch

from models.lstm_mdrnn import LSTMMDRNN
from models.ssm_mdrnn import SSMMDRNN
from models.lstm_diffusion import LSTMDiffusion
from models.ssm_diffusion import SSMDiffusion
from models.ensemble_memory import EnsembleMemory
from models.rssm import RSSM
from models.kvae_memory import KVAEMemory

MEMORY_CLASSES = {"lstm_mdrnn": LSTMMDRNN, "ssm_mdrnn": SSMMDRNN, "lstm_diffusion": LSTMDiffusion,
                  "ssm_diffusion": SSMDiffusion, "ensemble": EnsembleMemory, "rssm": RSSM, "kvae_memory": KVAEMemory}


def load_memory(path, device="cpu"):
    """Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device)
    model = MEMORY_CLASSES[ckpt["model"]](**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def load_original_mdrnn(path, device="cpu", gaussians=5):
    """Load a checkpoint from the original trainmdrnn.py (models/mdrnn.py MDRNN)
    into an equivalent LSTMMDRNN, without retraining.

    The weights map exactly: the LSTM is identical, and the original
    gmm_linear (hiddens -> (2L+1)G + 2) is split into the MDN head
    (first (2L+1)G outputs: mus, log-sigmas, pi logits) and the reward/done
    layer (last 2 outputs). Returns (model in eval mode, checkpoint dict).
    """
    ckpt = torch.load(path, map_location=device)
    sd = ckpt["state_dict"]
    hiddens = sd["rnn.weight_hh_l0"].shape[1]
    in_dim = sd["rnn.weight_ih_l0"].shape[1]
    n_out = sd["gmm_linear.weight"].shape[0]
    latents = (n_out - 2 - gaussians) // (2 * gaussians)
    actions = in_dim - latents
    assert (2 * latents + 1) * gaussians + 2 == n_out, "unexpected gmm_linear size; check --gaussians"

    model = LSTMMDRNN(latents, actions, hiddens, gaussians)
    split = n_out - 2
    new_sd = {f"backbone.rnn.{k[len('rnn.'):]}": v for k, v in sd.items() if k.startswith("rnn.")}
    new_sd["head.linear.weight"] = sd["gmm_linear.weight"][:split]
    new_sd["head.linear.bias"] = sd["gmm_linear.bias"][:split]
    new_sd["aux.weight"] = sd["gmm_linear.weight"][split:]
    new_sd["aux.bias"] = sd["gmm_linear.bias"][split:]
    model.load_state_dict(new_sd)
    return model.to(device).eval(), ckpt
