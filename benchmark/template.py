"""Additional descriptive baseline: five-band template matching on raw EEG."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raw_eeg
import operators as op
import numpy as np

SEED = 20261214
BLOCKS = np.arange(18)
TRAIN = np.stack([BLOCKS[BLOCKS != b] for b in BLOCKS])


def unit(a):
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    assert (lengths > 0).all()
    return a / lengths


def run(job):
    data_dir, sid = job
    eeg = raw_eeg.read(data_dir, sid)
    scores = np.zeros((18, 200, 200), dtype=np.float64)
    for band in range(5):
        wave = op.wave(eeg[..., :160], 125, band)
        wave -= wave.mean(axis=-1, keepdims=True)
        x = wave.reshape(18, 200, -1)
        for b, train in enumerate(TRAIN):
            assert len(train) == 17 and b not in train
            template = unit(x[train].mean(axis=0))
            order = np.random.default_rng(SEED + sid*100 + b).permutation(200)
            q = unit(x[b, order])
            r = q @ template.T
            scores[b, order] += ((band+1)**-1.25 + .25)*r*abs(r)
        del x, wave
    assert np.isfinite(scores).all()
    print(f"Template S{sid:02d} complete", flush=True)
    return (scores.argmax(-1) + 1).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if not __debug__ or args.workers < 1:
        p.error("Keep assertions enabled and use a positive worker count.")
    with ProcessPoolExecutor(args.workers) as pool:
        pred = np.stack(list(pool.map(run, [(args.data_dir, s) for s in range(1, 16)])))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "template.npz", pred=pred, sid=np.arange(1, 16),
                        train=TRAIN, test=BLOCKS, seed=SEED, prefix=160)


if __name__ == "__main__":
    main()
