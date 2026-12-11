"""Writes notebooks/baseline.ipynb (the Colab baseline) from the cell sources below."""

import json
from pathlib import Path

CELLS = [
    ("markdown", """# Baseline: does global data help map maize in Kenya?

Logistic regression on CropHarvest's monthly satellite features for the Kenya maize benchmark,
tuned by spatially grouped 5-fold CV, scored once on the fixed test polygons (polygon bootstrap),
with and without the global maize data added. Runtime on Colab: about 15 minutes, most of it the
1 GB download and reading 60k feature files."""),
    ("code", """!pip install -q --no-deps cropharvest
!pip install -q rasterio openpyxl"""),
    ("code", """import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cropharvest.countries import get_country_bbox
from cropharvest.datasets import CropHarvest, CropHarvestLabels, Task
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("cropharvest_data")
DATA_DIR.mkdir(exist_ok=True)
SEED = 0
N_FOLDS = 5
N_BLOCKS = 120
N_BOOTSTRAP = 2000
C_GRID = [0.01, 0.1, 1.0]
TEST_AREA = dict(min_lat=0.4, max_lat=0.8, min_lon=34.1, max_lon=34.5)"""),
    ("code", """kenya_bbox = get_country_bbox("Kenya")[0]
kenya_task = Task(kenya_bbox, "maize", balance_negative_crops=False, test_identifier="Kenya_maize")
kenya = CropHarvest(DATA_DIR, kenya_task, download=True)
x_kenya, y_kenya = kenya.as_array(flatten_x=True)

labels = CropHarvestLabels(DATA_DIR).as_geojson()
labels["key"] = labels["index"].astype(str) + "_" + labels["dataset"]
coordinates_by_key = labels.set_index("key")[["lat", "lon"]]
kenya_coordinates = coordinates_by_key.loc[[Path(path).stem for path in kenya.filepaths]].to_numpy()

test_parts = [instance for _, instance in kenya.test_data(flatten_x=True)]
labelled = np.concatenate([part.y for part in test_parts]) != -1
x_test = np.concatenate([part.x for part in test_parts])[labelled]
y_test = np.concatenate([part.y for part in test_parts])[labelled]
test_points = gpd.GeoSeries(
    gpd.points_from_xy(np.concatenate([part.lons for part in test_parts])[labelled],
                       np.concatenate([part.lats for part in test_parts])[labelled]),
    crs="EPSG:4326")

in_test_area = labels.lat.between(TEST_AREA["min_lat"], TEST_AREA["max_lat"]) & labels.lon.between(TEST_AREA["min_lon"], TEST_AREA["max_lon"])
test_polygons = labels[(labels.is_test == True) & (labels.geom_type == "Polygon") & in_test_area]
polygon_of_pixel = np.full(len(y_test), -1)
for polygon_id, polygon in enumerate(test_polygons.geometry):
    polygon_of_pixel[test_points.within(polygon).to_numpy()] = polygon_id
assert (polygon_of_pixel >= 0).all()

print(f"Kenya training points: {len(y_kenya)}, maize: {y_kenya.sum()}, inputs: {x_kenya.shape[1]}")
print(f"Test pixels: {len(y_test)}, maize: {y_test.sum()}, polygons with pixels: {len(np.unique(polygon_of_pixel))} of {len(test_polygons)}")
print("Pixels per polygon:", pd.Series(polygon_of_pixel).value_counts().describe()[["min", "50%", "max"]].to_dict())"""),
    ("code", """global_maize = CropHarvest(DATA_DIR, Task(target_label="maize", balance_negative_crops=False))
global_coordinates = coordinates_by_key.loc[[Path(path).stem for path in global_maize.filepaths]].to_numpy()
outside_kenya = [index for index, (lat, lon) in enumerate(global_coordinates) if not kenya_bbox.contains(lat, lon)]
x_global = np.stack([global_maize[index][0].reshape(-1) for index in outside_kenya])
y_global = np.array([global_maize.y_vals[index] for index in outside_kenya])

distance_km = np.min([6371 * np.arccos(np.clip(
    np.sin(np.radians(global_coordinates[outside_kenya, 0])) * np.sin(np.radians(lat))
    + np.cos(np.radians(global_coordinates[outside_kenya, 0])) * np.cos(np.radians(lat))
    * np.cos(np.radians(global_coordinates[outside_kenya, 1] - lon)), -1, 1))
    for lat, lon in zip(test_polygons.lat, test_polygons.lon)], axis=0)
print(f"Global maize-vs-rest points outside Kenya: {len(y_global)}, maize: {y_global.sum()}")
print(f"Nearest global training point to a test polygon: {distance_km.min():.0f} km")"""),
    ("code", """def grouped_folds(coordinates, targets):
    blocks = KMeans(N_BLOCKS, n_init=10, random_state=SEED).fit_predict(coordinates)
    splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(coordinates, targets, blocks))


def make_model(regularisation_c):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=regularisation_c, class_weight="balanced", max_iter=2000))


def stack(x_first, y_first, x_second, y_second):
    if x_second is None:
        return x_first, y_first
    return np.concatenate([x_first, x_second]), np.concatenate([y_first, y_second])


def cross_validate(folds, x_extra=None, y_extra=None):
    grid = []
    for regularisation_c in C_GRID:
        out_of_fold = np.zeros(len(y_kenya))
        fold_aucs = []
        for train_index, validation_index in folds:
            x_fit, y_fit = stack(x_kenya[train_index], y_kenya[train_index], x_extra, y_extra)
            model = make_model(regularisation_c).fit(x_fit, y_fit)
            out_of_fold[validation_index] = model.predict_proba(x_kenya[validation_index])[:, 1]
            fold_aucs.append(roc_auc_score(y_kenya[validation_index], out_of_fold[validation_index]))
        grid.append(dict(C=regularisation_c, fold_aucs=fold_aucs, mean_auc=np.mean(fold_aucs), out_of_fold=out_of_fold))
    best = max(grid, key=lambda row: row["mean_auc"])
    candidates = np.quantile(best["out_of_fold"], np.linspace(0.01, 0.99, 99))
    best["threshold"] = max(candidates, key=lambda threshold: f1_score(y_kenya, best["out_of_fold"] >= threshold))
    return best, grid


def polygon_bootstrap(metric, scores, second_scores=None):
    rng = np.random.default_rng(SEED)
    polygons = np.unique(polygon_of_pixel)
    values = []
    for _ in range(N_BOOTSTRAP):
        chosen = rng.choice(polygons, len(polygons), replace=True)
        index = np.concatenate([np.flatnonzero(polygon_of_pixel == polygon) for polygon in chosen])
        value = metric(y_test[index], scores[index])
        if second_scores is not None:
            value = metric(y_test[index], second_scores[index]) - value
        values.append(value)
    return np.quantile(values, [0.025, 0.975])"""),
    ("code", """folds = grouped_folds(kenya_coordinates, y_kenya)
print("Maize points per validation fold:", [int(y_kenya[validation_index].sum()) for _, validation_index in folds])

conditions = {"Kenya only": (None, None), "Kenya + global": (x_global, y_global)}
results, test_scores = {}, {}
for name, (x_extra, y_extra) in conditions.items():
    best, grid = cross_validate(folds, x_extra, y_extra)
    x_fit, y_fit = stack(x_kenya, y_kenya, x_extra, y_extra)
    scores = make_model(best["C"]).fit(x_fit, y_fit).predict_proba(x_test)[:, 1]
    predicted_maize = scores >= best["threshold"]
    test_scores[name] = scores
    results[name] = dict(
        C=best["C"], cv_auc_mean=best["mean_auc"], cv_auc_sd=float(np.std(best["fold_aucs"], ddof=1)),
        cv_fold_aucs=[round(auc, 3) for auc in best["fold_aucs"]],
        cv_grid={row["C"]: round(row["mean_auc"], 3) for row in grid}, threshold=float(best["threshold"]),
        test_auc=roc_auc_score(y_test, scores), test_auc_ci=polygon_bootstrap(roc_auc_score, scores).tolist(),
        test_f1=f1_score(y_test, predicted_maize), test_f1_ci=polygon_bootstrap(f1_score, predicted_maize.astype(float)).tolist(),
        n_train=len(y_fit))
    print(f"{name}: C={best['C']}, grouped-CV AUC {best['mean_auc']:.3f} ± {results[name]['cv_auc_sd']:.3f} (folds {results[name]['cv_fold_aucs']}), "
          f"threshold {best['threshold']:.3f}, test AUC {results[name]['test_auc']:.3f} {np.round(results[name]['test_auc_ci'], 3)}, "
          f"test F1 {results[name]['test_f1']:.3f} {np.round(results[name]['test_f1_ci'], 3)}")

gain_ci = polygon_bootstrap(roc_auc_score, test_scores["Kenya only"], test_scores["Kenya + global"])
gain = results["Kenya + global"]["test_auc"] - results["Kenya only"]["test_auc"]
print(f"Gain from global data: ΔAUC {gain:+.3f}, paired polygon bootstrap {np.round(gain_ci, 3)}")
json.dump(dict(results=results, gain=gain, gain_ci=gain_ci.tolist()), open("baseline_result.json", "w"), indent=1, default=float)"""),
    ("code", """figure, (cv_axis, test_axis) = plt.subplots(1, 2, figsize=(9, 3.8))
for position, (name, result) in enumerate(results.items()):
    cv_axis.scatter([position] * N_FOLDS, result["cv_fold_aucs"], color="#2a78d6", alpha=0.6)
    cv_axis.scatter(position, result["cv_auc_mean"], color="#0b0b0b", marker="_", s=400)
    test_axis.errorbar(position, result["test_auc"], color="#eb6834", fmt="o",
                       yerr=[[result["test_auc"] - result["test_auc_ci"][0]], [result["test_auc_ci"][1] - result["test_auc"]]], capsize=5)
for axis, title in ((cv_axis, "Grouped 5-fold CV AUC (folds and mean)"), (test_axis, "Test AUC, 95% polygon bootstrap")):
    axis.set_xticks([0, 1], list(results))
    axis.set_xlim(-0.5, 1.5)
    axis.axhline(0.5, color="#c3c2b7", linestyle=":")
    axis.set_title(title, fontsize=10, loc="left")
figure.suptitle("Logistic regression, Kenya maize benchmark", fontsize=11)
figure.tight_layout()
figure.savefig("baseline.png", dpi=160)"""),
]


def main() -> None:
    cells = []
    for kind, source in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                              "language_info": {"name": "python"}, "colab": {"provenance": []}},
                "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).with_name("baseline.ipynb")
    out.write_text(json.dumps(notebook, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
