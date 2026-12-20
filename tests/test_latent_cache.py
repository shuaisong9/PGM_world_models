"""LatentSequenceDataset gives the same windows as RolloutSequenceDataset followed by the VAE encoder."""
import json
import tempfile
import unittest
from os.path import join

import numpy as np
import torch
import torch.nn.functional as f

from data.latent_cache import LatentSequenceDataset, build_split
from data.loaders import RolloutSequenceDataset
from models.vae import VAE
from utils.misc import LSIZE, RED_SIZE, SIZE

SEQ_LEN = 8


def make_rollouts(root: str, lengths: list[int]) -> None:
    rng = np.random.RandomState(0)
    names = []
    for k, n in enumerate(lengths):
        name = f"rollout_{k}.npz"
        np.savez(join(root, name), observations=rng.randint(0, 256, (n, SIZE, SIZE, 3), dtype=np.uint8),
                 actions=rng.randn(n, 3), rewards=rng.randn(n), terminals=rng.rand(n) > 0.9)
        names.append(name)
    with open(join(root, "split.json"), "w") as fh:
        json.dump({"train": names, "val": [], "test": []}, fh)


class TestLatentCache(unittest.TestCase):
    def test_matches_frame_loader(self) -> None:
        torch.manual_seed(0)
        vae = VAE(3, LSIZE).eval()
        with tempfile.TemporaryDirectory() as root:
            make_rollouts(root, [20, 15, 30])
            build_split(vae, root, "train", join(root, "latents", "train"), torch.device("cpu"))
            frames = RolloutSequenceDataset(root, SEQ_LEN, lambda x: np.transpose(x, (0, 3, 1, 2)) / 255,
                                            buffer_size=2, split="train")
            cached = LatentSequenceDataset(join(root, "latents"), SEQ_LEN, buffer_size=2, split="train")
            for _ in range(3):   # buffers [0, 1], [2], [0, 1]: wraps like the frame loader
                frames.load_next_buffer()
                cached.load_next_buffer()
                self.assertEqual(len(frames), len(cached))
                for i in range(len(frames)):
                    obs, act, rew, term, nxt = frames[i]
                    c_obs, c_act, c_rew, c_term, c_nxt = cached[i]
                    for x, c in ((obs, c_obs), (nxt, c_nxt)):
                        x = f.interpolate(torch.from_numpy(x).contiguous().float(), size=RED_SIZE, mode='bilinear',
                                          align_corners=True)
                        with torch.no_grad():
                            mu, logsigma = vae.encoder(x)
                        np.testing.assert_allclose(c, torch.cat([mu, logsigma], 1).numpy(), atol=1e-5)
                    for x, c in ((act, c_act), (rew, c_rew), (term, c_term)):
                        self.assertEqual(c.dtype, np.float32)
                        np.testing.assert_allclose(c, x, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
