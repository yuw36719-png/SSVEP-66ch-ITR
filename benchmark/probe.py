"""Test two real CPU fits for future-sample and cross-query dependencies."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raw_eeg
import cpu_fit
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    # Block 1 is a query in both outer fold 0 and inner group 18.
    eeg = raw_eeg.read(args.data_dir, 6)
    ms = 40
    prefix = 35 + ms // 4
    for k in (0, 18):
        assert 0 not in cpu_fit.TRAIN[k] and cpu_fit.VAL[k][0] == 0
        expected = cpu_fit.fold(eeg, ms, k)
        altered = eeg.copy()
        altered[..., prefix:] = np.nan
        altered[0, 0, :, :prefix] = 0
        actual = cpu_fit.fold(altered, ms, k)
        for a, b in zip(expected[:2], actual[:2]):
            a, b = (z.reshape(-1, 200) for z in (a, b))
            assert np.isfinite(a).all() and np.isfinite(b).all()
            assert not np.array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1:], b[1:])
        np.testing.assert_array_equal(expected[2], actual[2])
        print(f"S6 / {ms} ms / fold {k}: unaffected scores and training distances match")


if __name__ == "__main__":
    main()
