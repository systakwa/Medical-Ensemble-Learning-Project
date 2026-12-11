"""Project 2: ANN vs ensemble benchmark on several disease datasets.

Run in Jupyter:  %run projet2_benchmark.py
All preprocessing is fitted inside each training fold (no data leakage).
"""
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
N_SPLITS, N_REPEATS = 5, 3
TUNE = False  # True: same random-search budget for every tunable model (much slower)
OUT = Path("results_projet2")

# Add your CSV files here: "name": ("path.csv", "target_column").
# The target must have exactly two classes; the positive (disease) class must sort last (e.g. 1).
CSV_DATASETS = {
    "liver": ("liver.xls", "Diagnosis"),
}


def load_datasets():
    bc = load_breast_cancer(as_frame=True)
    data = {"breast_cancer_wdbc": (bc.data, (bc.target == 0).astype(int))}  # 1 = malignant
    for name, (path, target) in CSV_DATASETS.items():
        df = pd.read_excel(path).drop_duplicates().dropna(subset=[target])
        classes = sorted(df[target].unique())
        assert len(classes) == 2, f"{name}: target must be binary, found {classes}"
        data[name] = (df.drop(columns=target), (df[target] == classes[1]).astype(int))
    return data


def preprocessing():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, make_column_selector(dtype_include=np.number)),
                              ("cat", cat, make_column_selector(dtype_exclude=np.number))])


def models():
    ann = MLPClassifier((64, 32), alpha=1e-3, early_stopping=True, max_iter=500, random_state=SEED)
    rf = RandomForestClassifier(200, random_state=SEED)
    gb = GradientBoostingClassifier(random_state=SEED)
    ada = AdaBoostClassifier(n_estimators=200, random_state=SEED)
    meta = LogisticRegression(max_iter=2000)
    base = [("rf", rf), ("gb", gb), ("ada", ada)]
    m = {
        "ANN": ann,
        "Bagging": BaggingClassifier(n_estimators=100, random_state=SEED),
        "RandomForest": rf,
        "ExtraTrees": ExtraTreesClassifier(200, random_state=SEED),
        "AdaBoost": ada,
        "GradientBoosting": gb,
        "SoftVoting": VotingClassifier(base, voting="soft"),
        "Stacking": StackingClassifier(base, final_estimator=meta, cv=5),
        "Stacking+ANN": StackingClassifier(base + [("ann", ann)], final_estimator=meta, cv=5),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                                     random_state=SEED, eval_metric="logloss")
    except ImportError:
        print("XGBoost missing: run  %pip install xgboost")
    return m


GRIDS = {
    "ANN": {"hidden_layer_sizes": [(32,), (64, 32), (128, 64)], "alpha": [1e-4, 1e-3, 1e-2],
            "learning_rate_init": [1e-3, 5e-3]},
    "Bagging": {"n_estimators": [50, 100, 200], "max_samples": [0.6, 0.8, 1.0]},
    "RandomForest": {"max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 5]},
    "ExtraTrees": {"max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 5]},
    "AdaBoost": {"n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.2, 1.0]},
    "GradientBoosting": {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3, 4]},
    "XGBoost": {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [3, 4, 6]},
}


def build(name, est):
    pipe = Pipeline([("prep", preprocessing()), ("model", clone(est))])
    if TUNE and name in GRIDS:
        grid = {f"model__{k}": v for k, v in GRIDS[name].items()}
        return RandomizedSearchCV(pipe, grid, n_iter=8, cv=3, scoring="roc_auc",
                                  random_state=SEED, n_jobs=-1)
    return pipe


def corrupt(X, X_train, kind, rng):
    """Degrade the test fold only: gaussian noise (0.2 std) or 10% missing values."""
    X = X.copy()
    num = X.select_dtypes(include=np.number).columns
    X[num] = X[num].astype(float)
    if kind == "noise":
        X[num] += rng.normal(0, 0.2, X[num].shape) * X_train[num].std().values
    else:
        X = X.mask(rng.random(X.shape) < 0.10)
    return X


def benchmark(data):
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    for dname, (X, y) in data.items():
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
            noisy = corrupt(Xte, Xtr, "noise", np.random.default_rng(fold))
            missing = corrupt(Xte, Xtr, "missing", np.random.default_rng(fold))
            for mname, est in models().items():
                model = build(mname, est)
                start = time.perf_counter()
                model.fit(Xtr, ytr)
                fit_time = time.perf_counter() - start
                proba = model.predict_proba(Xte)[:, 1]
                pred = (proba >= 0.5).astype(int)
                rows.append({
                    "dataset": dname, "model": mname, "fold": fold,
                    "accuracy": accuracy_score(yte, pred),
                    "precision": precision_score(yte, pred, zero_division=0),
                    "recall": recall_score(yte, pred),
                    "f1": f1_score(yte, pred),
                    "roc_auc": roc_auc_score(yte, proba),
                    "pr_auc": average_precision_score(yte, proba),
                    "auc_noise": roc_auc_score(yte, model.predict_proba(noisy)[:, 1]),
                    "auc_missing": roc_auc_score(yte, model.predict_proba(missing)[:, 1]),
                    "fit_seconds": fit_time,
                })
        print("done:", dname)
    return pd.DataFrame(rows)


def statistics(res):
    table = res.groupby(["dataset", "model"])["roc_auc"].mean().unstack()
    print("\nMean rank over datasets (1 = best):")
    print(table.rank(axis=1, ascending=False).mean().sort_values().round(2))
    if len(table) < 5:
        print("Add at least 5 datasets for a meaningful statistical test.")
        return
    p = friedmanchisquare(*[table[c] for c in table]).pvalue
    print(f"Friedman p-value: {p:.4f}")
    if p >= 0.05:
        print("No significant difference detected between models.")
        return
    best = table.mean().idxmax()
    pvals = sorted((wilcoxon(table[best], table[c]).pvalue if (table[best] != table[c]).any() else 1.0, c)
                   for c in table if c != best)
    running = 0
    print(f"Wilcoxon vs {best}, Holm-corrected:")
    for i, (pv, c) in enumerate(pvals):
        running = max(running, min(1, pv * (len(pvals) - i)))
        print(f"  {c:18s} p={running:.4f}")


def explain(data):
    """Permutation importance on held-out data: ANN vs Gradient Boosting."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED)
    out = []
    for dname, (X, y) in data.items():
        tr, te = next(cv.split(X, y))
        imp = {}
        for mname in ["ANN", "GradientBoosting"]:
            model = build(mname, models()[mname]).fit(X.iloc[tr], y.iloc[tr])
            r = permutation_importance(model, X.iloc[te], y.iloc[te], scoring="roc_auc",
                                       n_repeats=20, random_state=SEED)
            imp[mname] = pd.Series(r.importances_mean, index=X.columns)
        df = pd.DataFrame(imp)
        df.to_csv(OUT / f"importance_{dname}.csv")
        out.append({"dataset": dname, "spearman_ANN_vs_GB": spearmanr(df.ANN, df.GradientBoosting)[0]})
        df.sort_values("GradientBoosting").tail(10).plot.barh(title=f"Permutation importance: {dname}")
        plt.tight_layout()
        plt.savefig(OUT / f"importance_{dname}.png", dpi=150)
        plt.close()
    print("\nAgreement between explanations:")
    print(pd.DataFrame(out).round(3).to_string(index=False))


def bandit_selection(res, n_trials=500):
    """Contribution idea: UCB1 bandit chooses which model to evaluate next.

    Replays stored fold scores. Compared with uniform allocation at equal budget:
    how often is the truly best model (mean over all folds) selected?
    """
    out = []
    rng = np.random.default_rng(SEED)
    for dname, g in res.groupby("dataset"):
        scores = g.pivot(index="fold", columns="model", values="roc_auc").to_numpy()
        n_folds, k = scores.shape
        best = scores.mean(0).argmax()
        for budget in [2 * k, 4 * k]:
            hits = {"UCB1": 0, "uniform": 0}
            for _ in range(n_trials):
                order = np.array([rng.permutation(n_folds) for _ in range(k)])
                for strategy in hits:
                    n, total = np.zeros(k, int), np.zeros(k)
                    for t in range(budget):
                        if strategy == "uniform":
                            a = t % k
                        elif t < k:
                            a = t
                        else:  # exploration constant 0.05 suits the small spread of AUC values
                            ucb = total / n + 0.05 * np.sqrt(np.log(t) / n)
                            ucb[n >= n_folds] = -np.inf
                            a = ucb.argmax()
                        total[a] += scores[order[a, n[a]], a]
                        n[a] += 1
                    hits[strategy] += (total / n).argmax() == best
            out.append({"dataset": dname, "budget": budget,
                        **{s: h / n_trials for s, h in hits.items()}})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "bandit_selection.csv", index=False)
    print("\nProbability of selecting the best model:")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = load_datasets()
    results = benchmark(data)
    results.to_csv(OUT / "all_folds.csv", index=False)
    summary = results.drop(columns="fold").groupby(["dataset", "model"]).agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv")
    print(results.drop(columns=["fold", "dataset"]).groupby("model").mean().round(4).to_string())
    statistics(results)
    explain(data)
    bandit_selection(results)
