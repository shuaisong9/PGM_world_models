""" Keep only the BEST run of each model family for the figures and tables.

Runs of the same family are versions of one model, so the figures show the best of them (highest mean real-game
return on the 100 fixed tracks):
    *_v2 retrains            lstm_diffusion / lstm_diffusion_v2, ensemble5_lstm_mdrnn / _v2, ...
    *_nocap reruns           original_dream / original_dream_nocap, ...
    latent RSSM              rssm / rssm_long
    pixel RSSM (E9)          pixel_scratch / pixel_init
Experimental conditions stay separate: trained in the real game vs in the dream, and each dream temperature (tau).

    from analysis.best_runs import best_of_families
    returns = best_of_families(returns)            # {name: {seed: return}} -> only the best name per family
"""
import re

import numpy as np

MEMORY_FAMILY = {"rssm_long": "rssm", "pixel_scratch": "pixel_rssm", "pixel_init": "pixel_rssm"}


def family(name):
    """'original_dream_tau1.15_nocap' -> ('original', 'dream_tau1.15');  'lstm_diffusion_v2' -> ('lstm_diffusion', 'real')."""
    n = re.sub(r"_nocap$", "", name)
    if "_dream" in n:
        memory, cond = n.split("_dream", 1)
        cond = "dream" + cond                      # '' or '_tau1.15'
    else:
        memory, cond = n, "real"
    memory = re.sub(r"_v2$", "", memory)
    return MEMORY_FAMILY.get(memory, memory), cond


def best_of_families(returns, verbose=True):
    groups = {}
    for name, r in returns.items():
        groups.setdefault(family(name), []).append(name)
    keep = {}
    for key, names in sorted(groups.items()):
        # ties (same mean to the nearest point, e.g. -93 vs -93) go to the no-cap rerun, then to the longer-trained memory
        best = max(names, key=lambda n: (round(float(np.mean(list(returns[n].values())))), n.endswith("_nocap"), "_long" in n))
        keep[best] = returns[best]
        if verbose and len(names) > 1:
            others = ", ".join(f"{n} ({np.mean(list(returns[n].values())):.0f})" for n in names if n != best)
            print(f"[best of family {key[0]}/{key[1]}] {best} ({np.mean(list(returns[best].values())):.0f}); left out: {others}")
    return keep


SHORT = [("kvae_joint_k8_long", "kvae"), ("ensemble5_", "ens5_"), ("lstm_diffusion", "lstm_diff"), ("ssm_diffusion", "ssm_diff"),
         ("_nocap", ""), ("_dream", " dream"), ("_tau", " τ"), ("_v2", "")]


def label(name):
    """Short figure label: 'kvae_joint_k8_long_dream_nocap' -> 'kvae dream'. CSVs keep the full run names."""
    for a, b in SHORT:
        name = name.replace(a, b)
    return name
