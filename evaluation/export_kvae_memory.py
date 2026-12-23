""" Turn a trained KVAE from Experiment 8 into a memory model the controller can use.

FROZEN variant (uses the World Models VAE, so it lives next to the other memories):
    python -m evaluation.export_kvae_memory --variant frozen_k8_long
    -> exp_dir/memory/kvae_frozen_k8_long/best.tar
    controller: --logdir exp_dir --memory kvae_frozen_k8_long

JOINT variant (fine-tuned its own VAE, so it gets its own log directory with that VAE):
    python -m evaluation.export_kvae_memory --variant joint_k8_long
    -> exp_dir_kvae_joint_k8_long/vae/best.tar                       (the KVAE's own VAE)
       exp_dir_kvae_joint_k8_long/memory/kvae_joint_k8_long/best.tar (its Kalman dynamics)
    controller: --logdir exp_dir_kvae_joint_k8_long --memory kvae_joint_k8_long
The controller code is unchanged: it reads <logdir>/vae/best.tar and <logdir>/memory/<memory>/best.tar.
"""
import argparse
import os
from os.path import join

import torch

from utils.misc import LSIZE, ASIZE, RSIZE
from models.kvae_memory import KVAEMemory

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--variant", default="frozen_k8_long", help="folder in <logdir>/kvae/")
p.add_argument("--joint_logdir", default=None,
               help="where a joint variant is written (default: <logdir>_kvae_<variant>)")
args = p.parse_args()

ck = torch.load(join(args.logdir, "kvae", args.variant, "best.tar"), map_location="cpu", weights_only=False)
kwargs = dict(latents=LSIZE, actions=ASIZE, hiddens=RSIZE, state_dim=ck["state_dim"], K=ck["K"])
mem = KVAEMemory(**kwargs)
mem.dyn.load_state_dict(ck["dyn"])
name = "kvae_" + args.variant

if ck["joint"]:
    target = args.joint_logdir or f"{args.logdir.rstrip('/')}_kvae_{args.variant}"
    os.makedirs(join(target, "vae"), exist_ok=True)
    base = torch.load(join(args.logdir, "vae", "best.tar"), map_location="cpu", weights_only=False)
    vae_ck = dict(base)                       # same format as the World Models VAE checkpoint
    vae_ck["state_dict"] = ck["vae"]          # ... with the KVAE's fine-tuned weights
    torch.save(vae_ck, join(target, "vae", "best.tar"))
else:
    target = args.logdir

out = join(target, "memory", name)
os.makedirs(out, exist_ok=True)
torch.save({"model": "kvae_memory", "model_kwargs": kwargs, "state_dict": mem.state_dict(),
            "epoch": ck["epoch"], "precision": ck["elbo"]}, join(out, "best.tar"))
print(f"saved {out}/best.tar  (from {args.variant}, epoch {ck['epoch']})")
if ck["joint"]:
    print(f"saved {target}/vae/best.tar  (the KVAE's own fine-tuned VAE)")
print(f"train its controller with:  --logdir {target} --memory {name}")
