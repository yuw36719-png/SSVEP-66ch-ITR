"""Subject-level estimates and exact two-sided paired sign flips."""
import csv
from io import StringIO

import numpy as np
from scipy.stats import t


def contrasts(pairs, unit):
    rows = []
    for name, differences in pairs.items():
        d = np.asarray(differences, dtype=float)
        n = len(d)
        assert d.shape == (n,) and n in (10, 15) and np.isfinite(d).all()
        mean = float(d.mean())
        margin = float(t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
        masks = np.arange(2**n)[:, None] >> np.arange(n) & 1
        simulated = ((2 * masks - 1) * d).sum(1)
        p = (np.abs(simulated) >= abs(d.sum()) - 1e-10).mean()
        rows.append(dict(contrast=name, unit=unit, subjects=n, mean=mean,
                         ci95_low=mean-margin, ci95_high=mean+margin,
                         positive=int((d > 1e-10).sum()), negative=int((d < -1e-10).sum()),
                         tied=int((abs(d) <= 1e-10).sum()), p_exact=p))
    previous = 0.
    for i, row in enumerate(sorted(rows, key=lambda a: a["p_exact"])):
        previous = min(1., max(previous, (len(rows)-i) * row["p_exact"]))
        row["p_holm"] = previous
    return rows


def table(path, rows, write):
    data = StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    payload = data.getvalue().encode("utf-8")
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    elif path.read_bytes() != payload:
        raise ValueError(f"Recomputed table differs: {path.name}")
    if path.name != "subjects.csv":
        print(data.getvalue().strip())
