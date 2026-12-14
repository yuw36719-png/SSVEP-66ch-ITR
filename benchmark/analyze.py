"""Validate locked menus and recompute ITR from compact trial-level decisions."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from replay import HERE, ARMS, SEED, predefined
from paired import contrasts, table
import numpy as np
from scipy.special import xlogy

RESULTS = HERE / "results"
REF = HERE.parent / "reference"


def validate(z):
    for k, a in dict(sid=np.arange(1, 16), block=np.arange(1, 19), arms=ARMS, seed=SEED).items():
        np.testing.assert_array_equal(z[k], a)
    pred, ticks, split = z["pred"], z["ticks"], z["split"]
    assert pred.shape == ticks.shape == (15, 18, len(ARMS), 200)
    assert pred.dtype == ticks.dtype == np.uint8
    assert np.array_equal(pred > 0, ticks > 0) and ticks.max() <= 25
    assert split.shape == (15, 18, 18)
    menus = json.loads((REF / "historical_menus.json").read_bytes())
    assert len(menus) == 270
    reference = {}
    with gzip.open(REF / "decisions.csv.gz", "rt") as src:
        for row in csv.DictReader(src):
            key = tuple(int(row[k]) for k in ("sid", "block", "target"))
            assert key not in reference
            reference[key] = (int(row["pred"]), int(row["ms"]), int(row["n"]), row["menu"])
    assert len(reference) == 21420
    for s in range(15):
        for b in range(18):
            pattern = np.where(np.arange(18)//6 == b//6, 2, 1)
            pattern[b] = 0
            np.testing.assert_array_equal(split[s, b], pattern)
            f = menus[s*18+b]
            assert (f["sid"], f["block"]) == (s+1, b+1)
            ids = np.sort(np.asarray(f["ids"])) - 1
            assert len(np.unique(ids)) == len(ids)
            groups = {"fixed80": np.flatnonzero(np.isin(np.arange(200) % 5, [1, 3])),
                      "all200": np.arange(200), "matched_n": predefined(len(ids))}
            for i, name in enumerate(ARMS):
                menu, win = name.rsplit("_", 1)
                selected = groups.get(menu, ids)
                y = pred[s, b, i]
                np.testing.assert_array_equal(np.flatnonzero(y), selected)
                assert np.isin(y[selected], selected+1).all()
                if win != "dynamic":
                    assert (ticks[s, b, i, selected] == int(win)//20).all()
            for target in ids:
                ref = reference.pop((s+1, b+1, target+1))
                assert ref == (pred[s, b, 0, target], 20*int(ticks[s, b, 0, target]), len(ids), f["menu"])
    assert not reference
    return pred.astype(int), ticks.astype(int)*20


def measure(y, ms):
    # y: 18 x 200. Zero means the target was absent from that menu.
    block, col = np.nonzero(y)
    sizes = (y > 0).sum(1)
    n = sizes[block]
    wrong = y[block, col] != col+1
    q = wrong.mean()
    entropy_term = (xlogy(q, q) + xlogy(1-q, 1-q)) / np.log(2)
    info = (np.log2(n) - wrong*np.log2(n-1)).mean() + entropy_term
    avg = ms[block, col].mean()
    return dict(n_mean=sizes.mean(), n_min=int(n.min()), n_max=int(n.max()),
                trials=len(block), hits=int((~wrong).sum()), accuracy_pct=100*(1-q), ms=avg,
                itr=60000*info/(500+avg), with_latency=60000*info/(640+avg), one_second=60*info)


def summarize(pred, ms):
    people, summary, rates = [], [], {}
    for k, name in enumerate(ARMS):
        rows = [dict(arm=name, subject=s+1, **measure(pred[s, :, k], ms[s, :, k])) for s in range(15)]
        people.extend(rows)
        rates[name] = np.array([r["itr"] for r in rows])
        group = dict(arm=name, subjects=15)
        for key in list(rows[0])[2:]:
            fn = {"trials": sum, "hits": sum, "n_min": min, "n_max": max}.get(key, np.mean)
            group[key] = fn([r[key] for r in rows])
        summary.append(group)
    with (REF / "summary.csv").open() as f:
        ref = next(r for r in csv.DictReader(f) if r["arm"] == "fine_fused")
    for k, field in (("itr","itr"), ("ms","ms"), ("with_latency","wait"),
                     ("one_second","recorded"), ("n_mean","N"), ("hits","hits"), ("trials","trials")):
        assert abs(summary[0][k] - float(ref[field])) < 1e-7
    assert abs(summary[0]["accuracy_pct"] - 100*float(ref["accuracy"])) < 1e-7
    comparisons = ["personal_100", "fixed80_dynamic", "all200_dynamic", "matched_n_dynamic",
                   "no_rerank_dynamic", "global_dynamic"]
    pairs = {f"personal_dynamic_minus_{k}": rates["personal_dynamic"]-rates[k] for k in comparisons}
    return people, summary, contrasts(pairs, "bits_per_min")


def negative_control(pred):
    rng = np.random.default_rng(SEED)
    actual, expected = [], []
    for subject in pred[:, :, 0]:
        hits, n = 0, 0
        for y in subject:
            ids = np.flatnonzero(y)
            hits += int((y[ids] == rng.permutation(ids)+1).sum())
            n += len(ids)
        actual.append(hits/n)
        expected.append(18/n)
    return [dict(subjects=15, folds=270, seed=SEED, shuffled_label_pct=100*np.mean(actual),
                 chance_pct=100*np.mean(expected))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=RESULTS / "decisions.npz", type=Path)
    parser.add_argument("--template", default=RESULTS / "template.npz", type=Path)
    parser.add_argument("--write", type=Path, help="Write tables instead of checking the published values")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep assertions enabled.")
    with np.load(args.archive, allow_pickle=False) as z:
        pred, ms = validate(z)
    people, group, pairs = summarize(pred, ms)
    # This additional raw-EEG baseline was not part of the six paired tests.
    with np.load(args.template, allow_pickle=False) as z:
        blocks = np.arange(18)
        for key, expected in dict(sid=np.arange(1, 16), seed=SEED, prefix=160, test=blocks,
                                  train=[blocks[blocks != b] for b in blocks]).items():
            np.testing.assert_array_equal(z[key], expected)
        y = z["pred"]
        assert y.shape == (15, 18, 200) and y.dtype == np.uint8 and 1 <= y.min() <= y.max() <= 200
    template = [dict(arm="template200_500", subject=s+1,
                     **measure(a, np.full(a.shape, 500))) for s, a in enumerate(y)]
    people.extend(template)
    extra = dict(arm="template200_500", subjects=15)
    for key in list(template[0])[2:]:
        fn = {"trials": sum, "hits": sum, "n_min": min, "n_max": max}.get(key, np.mean)
        extra[key] = fn([r[key] for r in template])
    group.append(extra)
    for name, rows in (("subjects", people), ("summary", group), ("paired", pairs),
                       ("checks", negative_control(pred))):
        table((args.write or RESULTS) / f"{name}.csv", rows, args.write is not None)


if __name__ == "__main__":
    main()
