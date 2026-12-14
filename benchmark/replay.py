"""Replay locked outer folds without choosing any parameter on their outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reproduce as r  # sets BLAS threads before importing numpy
import model as m
import numpy as np

SEED = 20261214
MENUS = ("personal", "fixed80", "all200")
WINDOWS = ("dynamic", "100", "200", "500")
ARMS = [f"{key}_{win}" for key in MENUS for win in WINDOWS] + [
    "matched_n_dynamic", "no_rerank_dynamic", "global_dynamic"
]


def predefined(n):
    # Add down, up, right, left, centre in that order across all 40 patches.
    # The stride 17 is coprime to 40 and spreads a partial round over the grid.
    return np.sort(np.array([5 * ((17 * i) % 40) + p for p in (1, 3, 0, 2, 4)
                             for i in range(40)])[:n])


def decision(x, v, ids, fold, eta=.22, alpha=.8, order=None):
    # The order of observations is independent of target coordinates.
    if order is None:
        order = np.arange(len(ids))
    z = np.zeros_like(x)
    q = ids[order]
    z[:, ids] = m.correct(x[:, q], v[:, q], ids, fold["position"], eta, alpha)
    y, features = m.features(z, ids)
    _, gain = m.risks(features, np.asarray(fold["risk"], "f"))
    assert np.isfinite(gain).all()
    inv = np.argsort(order)
    return ids[y[:, inv]] + 1, gain[:, inv] <= np.float32(.05)


def check_split(f, sid, b):
    assert f["sid"] == sid and f["block"] == b
    group = set(range(1 + ((b-1)//6)*6, 7 + ((b-1)//6)*6))
    all_blocks = set(range(1, 19))
    assert sorted(f["inner_fit"]) == sorted(all_blocks - group)
    assert sorted(f["calibration"]) == sorted(group - {b})
    assert sorted(f["outer_fit"]) == sorted(all_blocks - {b})
    assert len(set(f["ids"])) == len(f["ids"]) == f["n"]
    assert set(f["ids"]) <= set(range(1, 201))


def replay(job):
    sid, scores, locks = job
    path = locks / "locks" / f"S{sid:02d}.json"
    assert r.sha(path) == json.loads((locks / "lock_hashes.json").read_bytes())[path.stem]
    folds = json.loads(path.read_bytes())
    assert len(folds) == 18
    x, v, _ = r.read(scores, sid, "outer")  # checks 21 masks for every score file
    shape = (18, len(ARMS), 200)
    pred = np.zeros(shape, np.uint8)
    ticks = np.zeros_like(pred)
    split = np.zeros((18, 18), np.uint8)
    for b, f in enumerate(folds):
        check_split(f, sid, b+1)
        split[b, np.asarray(f["inner_fit"])-1] = 1
        split[b, np.asarray(f["calibration"])-1] = 2
        personal = np.asarray(f["ids"])-1
        conditions = [
            ("personal", personal, .22, .8),
            ("fixed80", predefined(80), .22, .8),
            ("all200", np.arange(200), .22, .8),
            ("matched_n", predefined(len(personal)), .22, .8),
            ("no_rerank", personal, .22, 0.),
            ("global", personal, 0., 0.),
        ]
        for name, ids, eta, alpha in conditions:
            y, stop = decision(x[:, b], v[:, b], ids, f, eta, alpha)
            if name == "personal":
                # Replay a shorter stream with permuted observations. Test both
                # winners and unforced stop flags before forcing the last exit.
                order = np.random.default_rng(SEED + sid*100 + b).permutation(len(ids))
                for end in (5, 10, 25):
                    yp, sp = decision(x[:end, b], v[:end, b], ids, f, order=order)
                    np.testing.assert_array_equal(yp, y[:end])
                    np.testing.assert_array_equal(sp, stop[:end])
            stop[-1] = True
            for win in WINDOWS if name in MENUS else ("dynamic",):
                k = ARMS.index(f"{name}_{win}")
                ti = stop.argmax(0) if win == "dynamic" else int(win)//20-1
                pred[b, k, ids] = y[ti, np.arange(len(ids))]
                ticks[b, k, ids] = ti + 1
    print(f"S{sid:02d}: all 18 folds replayed", flush=True)
    return pred, ticks, split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--locks", type=Path, required=True, help="Results folder with locks/ and lock_hashes.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if not __debug__ or args.workers < 1:
        p.error("Keep assertions enabled and use a positive worker count.")
    jobs = [(s, args.scores, args.locks) for s in range(1, 16)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(replay, jobs))
    pred, ticks, split = (np.stack(a) for a in zip(*results))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "decisions.npz", arms=ARMS, pred=pred, ticks=ticks,
                        split=split, sid=np.arange(1, 16), block=np.arange(1, 19), seed=SEED)


if __name__ == "__main__":
    main()
