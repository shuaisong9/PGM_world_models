"""Checks for the Duckietown conversion and split. Run: python -m pytest tests/test_duckietown.py"""
import numpy as np

from data.split import make_split
from duckietown.convert import convert_episode


def _fake(T=6):
    obs = np.zeros((T, 120, 160, 3), np.uint8)
    for t in range(T):
        obs[t] = t
    return {"observations": obs, "actions": np.arange(2 * T, dtype=np.float64).reshape(T, 2),
            "rewards": np.arange(T, dtype=float), "terminals": np.zeros(T, bool),
            "d": np.arange(T) / 10, "phi": -np.arange(T) / 10, "sigma": 0.1}


def test_alignment():
    src = _fake()
    out = convert_episode(src)
    assert out["observations"].shape == (5, 64, 64, 3)
    # converted frame k is source frame k+1, the result of source action k
    for k in range(5):
        assert out["observations"][k, 0, 0, 0] == k + 1
        np.testing.assert_array_equal(out["actions"][k], src["actions"][k])
        assert np.isclose(out["d"][k], src["d"][k + 1])


def test_split_disjoint_and_deterministic():
    names = [f"r_{i:03d}" for i in range(240)]
    strata = [i % 4 for i in range(240)]
    a, b = make_split(names, strata, seed=0), make_split(names[::-1], strata[::-1], seed=0)
    assert a == b
    sets = [set(a[k]) for k in ("train", "val", "test")]
    assert sum(map(len, sets)) == 240 and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert (len(sets[0]), len(sets[1]), len(sets[2])) == (192, 24, 24)
    assert make_split(names, strata, seed=1) != a


def test_buffer_covers_split(tmp_path):
    import json
    from data.loaders import RolloutObservationDataset
    names = []
    (tmp_path / "r").mkdir()
    for i in range(5):
        n = f"r/{i}.npz"
        np.savez(tmp_path / n, observations=np.zeros((3, 4, 4, 3), np.uint8), rewards=np.zeros(3))
        names.append(n)
    (tmp_path / "split.json").write_text(json.dumps({"train": names, "val": [], "test": []}))
    ds = RolloutObservationDataset(str(tmp_path), lambda x: x, buffer_size=1000, split="train")
    for _ in range(3):
        ds.load_next_buffer()
        assert len(ds) == 15


def test_drop_mask_rates():
    from duckietown.belief import drop_mask
    for B in (1, 10):
        m = drop_mask((200, 2000), 0.25, 0, B)
        assert m[:, 0].all() and abs((1 - m.mean()) - 0.25) < 0.02
        runs = np.diff(np.flatnonzero(np.diff(np.r_[1, m[0].astype(int), 1]) != 0))[::2]
        assert abs(runs.mean() - B) < 0.3 * B + 0.2
