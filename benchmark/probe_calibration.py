"""Probe the inner calibration boundary using precomputed S6 scores."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce as r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--locks", required=True, type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Keep assertions enabled.")
    path = args.locks / "locks/S06.json"
    assert r.sha(path) == json.loads((args.locks / "lock_hashes.json").read_bytes())["S06"]
    original = json.loads(path.read_bytes())
    x, v, dist = r.read(args.scores, 6, "inner")
    for g in range(3):
        first = 6*g
        a = x[:, first:first+6].copy()
        b = v[:, first:first+6].copy()
        # Replace every score for the held-out block. Refit and compare only
        # that block's plan: the other five plans legitimately use these scores.
        a[:, 0] = 0.
        b[:, 0] = 0.
        fitted = r.calibrate_group(6, g, a, b, dist)[0]
        assert fitted == original[first], f"Plan changed in block {first+1}"
        print(f"S6 block {first+1}: menu, risk and position parameters unchanged")


if __name__ == "__main__":
    main()
