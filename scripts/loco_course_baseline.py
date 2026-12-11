"""Course-method baseline for the leave-one-country-out study.

Re-runs the leave-one-country-out protocol of the paper (Appendix D) with the
course baseline, class-balanced logistic regression on the 216 raw features,
in two conditions: local points only, and local points pooled with every
labelled point outside the country. Spatial blocks, held-out test region and
subsample sizes follow the paper: 12 k-means blocks per country, 4 held out,
local set subsampled to 64, 256, 1,024 or all points, three seeds. The splits
are drawn afresh (the original run's splits were lost), so the numbers are
comparable in distribution with the sequence-model rows, not paired with them.

Usage: python3 scripts/loco_course_baseline.py <cropharvest data dir> <out csv> [<country shapefile dir>]
The data dir holds labels.geojson, features/arrays/*.h5 and
features/normalizing_dict.h5 from the CropHarvest Zenodo record 10251170.
Points are assigned to countries with the Natural Earth shapefile shipped in
the cropharvest package (cropharvest/country_shapefile); pass that directory
as the third argument or copy it to <data dir>/country_shapefile.
"""
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import Point, shape
from shapely.strtree import STRtree
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

COUNTRIES = [
    "Brazil", "Burkina Faso", "Canada", "Democratic Republic of the Congo", "Ethiopia", "France",
    "Germany", "India", "Kazakhstan", "Kenya", "Madagascar", "Mali", "China", "Russia", "Rwanda",
    "Senegal", "South Africa", "Sudan", "United Republic of Tanzania", "Togo", "Uganda",
    "United States of America",
]
SIZES = [64, 256, 1024, None]
SEEDS = [0, 1, 2]
C_GRID = [0.01, 0.1, 1.0]
C_POOLED = 0.01  # the value the Kenya + global condition selected in Table 1; not re-tuned per country
N_BLOCKS, N_HELD_OUT = 12, 4


def load_points(data_dir: Path):
    labels = json.load(open(data_dir / "labels.geojson"))["features"]
    rows = []
    for f in labels:
        p = f["properties"]
        if p.get("is_test"):
            continue
        path = data_dir / "features" / "arrays" / f"{p['index']}_{p['dataset']}.h5"
        if path.exists():
            rows.append((p["lat"], p["lon"], int(p["is_crop"]), str(path)))
    df = pd.DataFrame(rows, columns=["lat", "lon", "is_crop", "path"])
    hf = h5py.File(data_dir / "features" / "normalizing_dict.h5", "r")
    mean, std = hf["mean"][:], hf["std"][:]
    X = np.empty((len(df), 12 * 18), dtype=np.float32)
    for i, path in enumerate(df["path"]):
        arr = h5py.File(path, "r")["array"][:]
        X[i] = ((arr - mean) / std).reshape(-1)
    return df, X


def assign_countries(df: pd.DataFrame, shp_path: Path) -> np.ndarray:
    sf = shapefile.Reader(str(shp_path))
    field = "ADMIN" if "ADMIN" in [f[0] for f in sf.fields[1:]] else "NAME"
    names = [rec.as_dict()[field] for rec in sf.records()]
    polys = [shape(s.__geo_interface__) for s in sf.shapes()]
    tree = STRtree(polys)
    out = np.array([""] * len(df), dtype=object)
    for i, (lat, lon) in enumerate(zip(df["lat"], df["lon"])):
        pt = Point(lon, lat)
        for j in tree.query(pt):
            if polys[j].contains(pt):
                out[i] = names[j]
                break
    return out


def fit_lr(Xtr, ytr, C):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500)
    clf.fit(sc.transform(Xtr), ytr)
    return sc, clf


def select_c(X, y, blocks, seed):
    """3-fold grouped CV over the local blocks; folds whose validation part lacks a class are skipped."""
    uniq = np.unique(blocks)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, 3)
    scores = {}
    for C in C_GRID:
        vals = []
        for fold in folds:
            va = np.isin(blocks, fold)
            if len(np.unique(y[va])) < 2 or len(np.unique(y[~va])) < 2:
                continue
            sc, clf = fit_lr(X[~va], y[~va], C)
            vals.append(roc_auc_score(y[va], clf.decision_function(sc.transform(X[va]))))
        scores[C] = np.mean(vals) if vals else np.nan
    if all(np.isnan(v) for v in scores.values()):
        return 1.0
    return max(scores, key=lambda c: (np.nan_to_num(scores[c], nan=-1), -c))


def subsample(idx, y, n, rng):
    if n is None or n >= len(idx):
        return idx
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    n_pos = max(1, min(len(pos), int(round(n * len(pos) / len(idx)))))
    n_neg = max(1, min(len(neg), n - n_pos))
    return np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])


def main():
    data_dir, out_csv = Path(sys.argv[1]), Path(sys.argv[2])
    t0 = time.time()
    df, X = load_points(data_dir)
    print(f"{len(df)} training points with features, loaded in {time.time() - t0:.0f}s", flush=True)
    shp_dirs = [Path(sys.argv[3])] if len(sys.argv) > 3 else []
    shp_dirs += [data_dir / "country_shapefile", data_dir.parent / "whl" / "cropharvest" / "country_shapefile"]
    shp = next((p for d in shp_dirs for p in sorted(d.glob("*.shp"))), None)
    if shp is None:
        sys.exit("country shapefile not found: pass the cropharvest package's country_shapefile directory as the third argument")
    df["country"] = assign_countries(df, shp)
    counts = df.groupby("country")["is_crop"].agg(["count", "sum"])
    print(counts.loc[[c for c in COUNTRIES if c in counts.index]], flush=True)
    y_all = df["is_crop"].to_numpy()
    results = []
    for country in COUNTRIES:
        in_c = (df["country"] == country).to_numpy()
        if in_c.sum() < 700 or len(np.unique(y_all[in_c])) < 2:
            print(f"skip {country}: {in_c.sum()} points", flush=True)
            continue
        idx_c, idx_g = np.where(in_c)[0], np.where(~in_c)[0]
        coords = df.loc[in_c, ["lat", "lon"]].to_numpy()
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            blocks = KMeans(N_BLOCKS, n_init=4, random_state=seed).fit_predict(coords)
            for attempt in range(20):  # redraw if the test region lacks a class
                held = rng.choice(N_BLOCKS, N_HELD_OUT, replace=False)
                te = np.isin(blocks, held)
                if len(np.unique(y_all[idx_c[te]])) == 2 and len(np.unique(y_all[idx_c[~te]])) == 2:
                    break
            test_idx, pool_idx, pool_blocks = idx_c[te], idx_c[~te], blocks[~te]
            for size in SIZES:
                loc = subsample(np.arange(len(pool_idx)), y_all[pool_idx], size, rng)
                tr_idx, tr_blocks = pool_idx[loc], pool_blocks[loc]
                C = select_c(X[tr_idx], y_all[tr_idx], tr_blocks, seed)
                sc, clf = fit_lr(X[tr_idx], y_all[tr_idx], C)
                auc_local = roc_auc_score(y_all[test_idx], clf.decision_function(sc.transform(X[test_idx])))
                pooled = np.concatenate([tr_idx, idx_g])
                sc2, clf2 = fit_lr(X[pooled], y_all[pooled], C_POOLED)
                auc_pooled = roc_auc_score(y_all[test_idx], clf2.decision_function(sc2.transform(X[test_idx])))
                results.append(dict(country=country, seed=seed, size=size or "all", n_local=len(tr_idx),
                                    n_test=len(test_idx), C_local=C, auc_local=auc_local, auc_pooled=auc_pooled))
                print(f"{country:34s} seed={seed} size={size or 'all':>4} n={len(tr_idx):5d} C={C:<5} "
                      f"local={auc_local:.3f} pooled={auc_pooled:.3f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(results).to_csv(out_csv, index=False)
    res = pd.DataFrame(results)
    res.to_csv(out_csv, index=False)
    res["size"] = res["size"].astype(str)
    summary = res.groupby(["country", "size"])[["auc_local", "auc_pooled"]].mean().groupby("size").mean()
    print("\nmean test-region AUC over countries (seeds averaged first):\n",
          summary.reindex(["64", "256", "1024", "all"]).round(3), flush=True)


if __name__ == "__main__":
    main()
