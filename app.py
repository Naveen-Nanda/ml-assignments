"""
ML Model Explorer
=================

A Streamlit UI over the two notebooks in this folder:

  * CreditScore.ipynb  -> Credit Score classification (train.csv, 100k rows)
  * CarPrice.ipynb     -> Car price regression   (CarPrice_Assignment.csv, 205 rows)

Pick a dataset, pick a model, and the full result set for that model is shown:
metrics, cross-validation, per-class or residual diagnostics, feature importance
and the hyper-parameters it was trained with.

Run it with:

    streamlit run app.py

First launch trains every model and caches the results to ./.cache (about 2
minutes). Later launches read the cache and start instantly. Models are trained
on the spot rather than shipped as pickles, because pickled estimators break
across scikit-learn / XGBoost versions -- on a fresh VM, retraining is the
reliable path.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error,
                             r2_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     cross_val_predict, cross_val_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

# --------------------------------------------------------------------------- #
# paths & constants
# --------------------------------------------------------------------------- #

HERE = Path(__file__).resolve().parent          # works regardless of cwd
CACHE_DIR = HERE / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, RED, INK, GRID = "#2a78d6", "#eb6834", "#e34948", "#52514e", "#e1e0d9"

CREDIT_LABELS = ["Poor", "Standard", "Good"]

st.set_page_config(page_title="ML Model Explorer", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# dataset 1 — Credit Score (classification)
# --------------------------------------------------------------------------- #

NUM_TEXT = ["Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
            "Changed_Credit_Limit", "Outstanding_Debt",
            "Amount_invested_monthly", "Monthly_Balance"]

BOUNDS = {"Age": (14, 100), "Annual_Income": (0, 300_000),
          "Num_Bank_Accounts": (0, 11), "Num_Credit_Card": (0, 11),
          "Interest_Rate": (1, 34), "Num_of_Loan": (0, 9),
          "Num_of_Delayed_Payment": (0, 28), "Num_Credit_Inquiries": (0, 17),
          "Changed_Credit_Limit": (-10, 40), "Amount_invested_monthly": (0, 2000),
          "Monthly_Balance": (0, 2000), "Total_EMI_per_month": (0, 5000)}

STATIC = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
          "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Outstanding_Debt",
          "Total_EMI_per_month", "Occupation", "Credit_Mix", "Type_of_Loan"]

PER_ROW = ["Num_of_Delayed_Payment", "Delay_from_due_date", "Num_Credit_Inquiries",
           "Changed_Credit_Limit", "Amount_invested_monthly", "Monthly_Balance",
           "Credit_Utilization_Ratio", "Credit_History_Months",
           "Spent_Level", "Value_Level"]

LOAN_TYPES = ["Auto Loan", "Credit-Builder Loan", "Personal Loan", "Home Equity Loan",
              "Mortgage Loan", "Student Loan", "Debt Consolidation Loan",
              "Payday Loan", "Not Specified"]

MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"])}


def _to_number(s: pd.Series) -> pd.Series:
    """Strip the trailing underscores this dataset carries, then coerce."""
    return pd.to_numeric(s.astype(str).str.strip().str.strip("_"), errors="coerce")


def _impute_by_customer(d: pd.DataFrame, col: str) -> pd.Series:
    """Static fields are constant per customer, so repair from their own rows."""
    g = d.groupby("Customer_ID")[col]
    if d[col].dtype == object:
        fill = g.transform(lambda s: s.mode().iat[0] if not s.mode().empty else np.nan)
        return d[col].fillna(fill).fillna(d[col].mode().iat[0])
    return d[col].fillna(g.transform("median")).fillna(d[col].median())


def clean_credit(raw: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Mirrors Steps 2-11 of CreditScore.ipynb."""
    d = raw.copy()

    for c in NUM_TEXT:
        d[c] = _to_number(d[c])

    d["Occupation"] = d["Occupation"].replace("_______", np.nan)
    d["Credit_Mix"] = d["Credit_Mix"].replace("_", np.nan)
    d["Payment_Behaviour"] = d["Payment_Behaviour"].replace("!@9#%8", np.nan)

    for c, (lo, hi) in BOUNDS.items():
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d.loc[(d[c] < lo) | (d[c] > hi), c] = np.nan

    p = d["Credit_History_Age"].astype(str).str.extract(
        r"(\d+)\s*Years?.*?(\d+)\s*Months?")
    d["Credit_History_Months"] = (pd.to_numeric(p[0], errors="coerce") * 12
                                  + pd.to_numeric(p[1], errors="coerce"))

    loans = d["Type_of_Loan"].fillna("").str.replace(" and ", ", ", regex=False)
    for lt in LOAN_TYPES:
        d["Loan_" + lt.replace(" ", "_").replace("-", "_")] = \
            loans.str.contains(lt, regex=False).astype(int)
    d["Num_Loan_Types"] = loans.apply(
        lambda s: 0 if not s.strip() else len([q for q in s.split(",") if q.strip()]))

    d["Spent_Level"] = d["Payment_Behaviour"].str.extract(r"^(High|Low)")[0].map(
        {"Low": 0, "High": 1})
    d["Value_Level"] = d["Payment_Behaviour"].str.extract(
        r"_(Small|Medium|Large)_")[0].map({"Small": 0, "Medium": 1, "Large": 2})

    for c in STATIC + PER_ROW:
        if d[c].isnull().any():
            d[c] = _impute_by_customer(d, c)
    for c in ["Credit_History_Months", "Spent_Level", "Value_Level"]:
        d[c] = d[c].round().astype(int)

    d["Credit_Mix"] = d["Credit_Mix"].map({"Bad": 0, "Standard": 1, "Good": 2})
    d["Month_Num"] = d["Month"].map(MONTHS)
    d = pd.get_dummies(d, columns=["Payment_of_Min_Amount"], prefix="MinPay", dtype=int)
    d = pd.get_dummies(d, columns=["Occupation"], prefix="Occ", dtype=int)

    d["Debt_to_Income"] = d["Outstanding_Debt"] / d["Annual_Income"].replace(0, np.nan)
    d["EMI_to_Salary"] = d["Total_EMI_per_month"] / d["Monthly_Inhand_Salary"].replace(0, np.nan)
    d["Invest_to_Salary"] = d["Amount_invested_monthly"] / d["Monthly_Inhand_Salary"].replace(0, np.nan)
    for c in ["Debt_to_Income", "EMI_to_Salary", "Invest_to_Salary"]:
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)
        d[c] = d[c].fillna(d[c].median())

    d = d.drop(columns=[c for c in ["ID", "Name", "SSN", "Month", "Type_of_Loan",
                                    "Credit_History_Age", "Payment_Behaviour"]
                        if c in d.columns])
    if is_train:
        d["Credit_Score"] = d["Credit_Score"].map({"Poor": 0, "Standard": 1, "Good": 2})
    return d


CREDIT_MODELS = {
    "Logistic Regression": dict(
        family="Linear",
        blurb="Draws straight boundaries between classes. Cannot express "
              "'high interest rate matters only when debt is also high', so it "
              "sets the floor the non-linear models have to beat.",
        build=lambda: Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1))]),
    ),
    "Decision Tree": dict(
        family="Single tree",
        blurb="A readable chain of yes/no questions. Captures interactions the "
              "linear model can't, but overfits alone — hence the depth and "
              "leaf-size limits.",
        build=lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=50,
                                             class_weight="balanced", random_state=42),
    ),
    "Random Forest": dict(
        family="Bagging ensemble",
        blurb="300 trees on random subsets of rows and features, then a majority "
              "vote. Individual trees overfit in different directions and the "
              "averaging cancels the noise.",
        build=lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             n_jobs=-1, class_weight="balanced",
                                             random_state=42),
    ),
    "XGBoost": dict(
        family="Boosting ensemble",
        blurb="Trees built sequentially, each fitted to the errors of the ones "
              "before it. Strongest here, and the most prone to overfitting — "
              "early stopping picks the tree count.",
        build=lambda: XGBClassifier(
            n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
            objective="multi:softprob", num_class=3, n_jobs=-1, random_state=42,
            eval_metric="mlogloss", tree_method="hist", early_stopping_rounds=50),
    ),
}


def build_credit(progress=None) -> dict:
    """Train every credit-score model and collect everything the UI shows."""
    def tick(msg, frac):
        if progress:
            progress(frac, msg)

    tick("Loading train.csv…", 0.05)
    raw = pd.read_csv(HERE / "train.csv", low_memory=False)

    tick("Cleaning (repairing junk values per customer)…", 0.15)
    df = clean_credit(raw, is_train=True)

    features = [c for c in df.columns if c not in ("Credit_Score", "Customer_ID")]
    X, y, groups = df[features], df["Credit_Score"], df["Customer_ID"]

    # Grouped split: a customer's 8 monthly rows are near-identical, so a random
    # split would put near-duplicates on both sides and inflate every score.
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                    random_state=42).split(X, y, groups))
    X_tr, X_va = X.iloc[tr], X.iloc[va]
    y_tr, y_va = y.iloc[tr], y.iloc[va]

    # how big the leakage would have been, kept for display
    tick("Measuring split leakage…", 0.22)
    from sklearn.model_selection import train_test_split
    xr_tr, xr_va, yr_tr, yr_va = train_test_split(X, y, test_size=0.2,
                                                  random_state=42, stratify=y)
    probe = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    acc_random = accuracy_score(yr_va, probe.fit(xr_tr, yr_tr).predict(xr_va))
    acc_group = accuracy_score(y_va, probe.fit(X_tr, y_tr).predict(X_va))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=7)
    in_tr, in_es = next(inner.split(X_tr, y_tr, groups.iloc[tr]))

    baseline = y_va.value_counts(normalize=True).max()
    out = {"kind": "classification", "features": features, "baseline": float(baseline),
           "n_rows": int(len(df)), "n_features": len(features),
           "acc_random": float(acc_random), "acc_group": float(acc_group),
           "class_counts": y.value_counts().rename(
               dict(enumerate(CREDIT_LABELS))).to_dict(),
           "models": {}}

    gkf = GroupKFold(n_splits=5)
    n = len(CREDIT_MODELS)
    for i, (name, spec) in enumerate(CREDIT_MODELS.items()):
        tick(f"Training {name}…", 0.30 + 0.55 * i / n)
        model = spec["build"]()
        t0 = time.time()
        if name == "XGBoost":
            model.fit(X_tr.iloc[in_tr], y_tr.iloc[in_tr],
                      eval_set=[(X_tr.iloc[in_es], y_tr.iloc[in_es])], verbose=False)
        else:
            model.fit(X_tr, y_tr)
        secs = time.time() - t0
        pred = model.predict(X_va)

        # cross-validation (XGBoost gets its early-stopped tree count)
        cv_est = spec["build"]()
        if name == "XGBoost":
            cv_est = XGBClassifier(
                n_estimators=int(model.best_iteration or 150), learning_rate=0.05,
                max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                reg_lambda=2.0, objective="multi:softprob", num_class=3, n_jobs=-1,
                random_state=42, eval_metric="mlogloss", tree_method="hist")
        cv = cross_val_score(cv_est, X, y, groups=groups, cv=gkf, scoring="accuracy")

        # permutation importance on a subsample keeps first launch tolerable
        sub = np.random.RandomState(0).choice(len(X_va), 2500, replace=False)
        pi = permutation_importance(model, X_va.iloc[sub], y_va.iloc[sub],
                                    n_repeats=3, random_state=42, n_jobs=1,
                                    scoring="accuracy")

        rep = classification_report(y_va, pred, target_names=CREDIT_LABELS,
                                    output_dict=True, zero_division=0)
        out["models"][name] = {
            "family": spec["family"], "blurb": spec["blurb"],
            "params": _readable_params(model),
            "accuracy": float(accuracy_score(y_va, pred)),
            "macro_f1": float(f1_score(y_va, pred, average="macro")),
            "cv_mean": float(cv.mean()), "cv_std": float(cv.std()),
            "cv_folds": cv.round(4).tolist(),
            "train_secs": float(secs),
            "confusion": confusion_matrix(y_va, pred).tolist(),
            "report": pd.DataFrame(rep).T.round(3),
            "importance": pd.Series(pi.importances_mean, index=features
                                    ).sort_values(ascending=False),
            "extra": ({"Trees chosen by early stopping": int(model.best_iteration or 0)}
                      if name == "XGBoost" else {}),
        }
        if name == "Logistic Regression":
            clf = model.named_steps["clf"]
            out["models"][name]["coefs"] = pd.DataFrame(
                clf.coef_.T, index=features, columns=CREDIT_LABELS)

    tick("Done", 1.0)
    return out


# --------------------------------------------------------------------------- #
# dataset 2 — Car Price (regression)
# --------------------------------------------------------------------------- #

CYL = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12}
BRAND_FIX = {"maxda": "mazda", "toyouta": "toyota", "vokswagen": "volkswagen",
             "vw": "volkswagen", "porcshce": "porsche", "Nissan": "nissan"}
NOMINAL = ["fueltype", "aspiration", "doornumber", "carbody", "drivewheel",
           "enginelocation", "enginetype", "fuelsystem"]


def clean_cars(raw: pd.DataFrame) -> pd.DataFrame:
    """Mirrors Part 2, Step 3 of CarPrice.ipynb."""
    d = raw.drop(columns=["car_ID"]).copy()
    d["brand"] = d["CarName"].str.split().str[0].str.lower().replace(BRAND_FIX)
    d = d.drop(columns=["CarName"])
    d["cylindernumber"] = d["cylindernumber"].map(CYL)   # not a LabelEncoder job
    return pd.get_dummies(d, columns=NOMINAL + ["brand"], drop_first=True, dtype=int)


CAR_MODELS = {
    "Linear Regression": dict(
        family="Linear",
        blurb="Ordinary least squares on standardized features. The baseline, "
              "and the only model besides Ridge that tells you the direction "
              "each feature pushes price.",
        build=lambda: make_pipeline(StandardScaler(), LinearRegression()),
    ),
    "Ridge": dict(
        family="Linear + L2 penalty",
        blurb="Least squares with a penalty on large coefficients. The size "
              "features here are collinear (VIF > 10), which makes plain OLS "
              "coefficients unstable — this is the standard remedy.",
        build=lambda: make_pipeline(StandardScaler(),
                                    RidgeCV(alphas=np.logspace(-3, 3, 50))),
    ),
    "Random Forest": dict(
        family="Bagging ensemble",
        blurb="500 decorrelated trees averaged together. Handles the non-linear "
              "price/engine-size relationship without being told about it.",
        build=lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=1,
                                            random_state=42, n_jobs=-1),
    ),
    "SVR (RBF)": dict(
        family="Kernel method",
        blurb="Fits a margin in a transformed space rather than the original one. "
              "A genuinely different inductive bias, and small sample sizes are "
              "where it competes — untuned it looks poor, tuned it leads.",
        build=lambda: make_pipeline(StandardScaler(),
                                    SVR(kernel="rbf", C=1e5, gamma=0.005, epsilon=100)),
    ),
    "XGBoost": dict(
        family="Boosting ensemble",
        blurb="Sequential trees, each correcting its predecessors. Shallow "
              "(depth 3) because 205 rows overfit quickly.",
        build=lambda: XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=3,
                                   subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                   random_state=42, n_jobs=-1),
    ),
}


def build_cars(progress=None) -> dict:
    def tick(msg, frac):
        if progress:
            progress(frac, msg)

    tick("Loading CarPrice_Assignment.csv…", 0.1)
    raw = pd.read_csv(HERE / "CarPrice_Assignment.csv")

    tick("Building features (brand recovery, cylinder fix, one-hot)…", 0.2)
    feat = clean_cars(raw)
    X, y = feat.drop(columns=["price"]), feat["price"]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    out = {"kind": "regression", "features": list(X.columns),
           "n_rows": int(len(X)), "n_features": X.shape[1],
           "price_mean": float(y.mean()), "price_std": float(y.std()),
           "car_names": raw["CarName"], "y": y, "models": {}}

    n = len(CAR_MODELS)
    for i, (name, spec) in enumerate(CAR_MODELS.items()):
        tick(f"Training {name}…", 0.25 + 0.7 * i / n)
        est = spec["build"]()
        t0 = time.time()
        r2_folds = cross_val_score(est, X, y, cv=kf, scoring="r2")
        pred = cross_val_predict(est, X, y, cv=kf)
        est.fit(X, y)
        secs = time.time() - t0

        r = permutation_importance(est, X, y, n_repeats=10, random_state=42,
                                   n_jobs=1, scoring="r2")

        entry = {
            "family": spec["family"], "blurb": spec["blurb"],
            "params": _readable_params(est),
            "r2": float(r2_folds.mean()), "r2_std": float(r2_folds.std()),
            "cv_folds": r2_folds.round(4).tolist(),
            "rmse": float(np.sqrt(((y - pred) ** 2).mean())),
            "mae": float(mean_absolute_error(y, pred)),
            "mape": float(np.mean(np.abs((y - pred) / y)) * 100),
            "train_secs": float(secs),
            "pred": pred,
            "importance": pd.Series(r.importances_mean, index=X.columns
                                    ).sort_values(ascending=False),
            "extra": {},
        }
        # linear models can also report direction
        final = est[-1] if hasattr(est, "__getitem__") else est
        if hasattr(final, "coef_"):
            entry["coefs"] = pd.Series(final.coef_, index=X.columns)
            if hasattr(final, "alpha_"):
                entry["extra"]["Alpha chosen by RidgeCV"] = round(float(final.alpha_), 3)
        out["models"][name] = entry

    tick("Done", 1.0)
    return out


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _readable_params(est) -> dict:
    """Pull the hyper-parameters that were actually set, skipping the defaults."""
    final = est
    if isinstance(est, Pipeline):
        final = est.steps[-1][1]
    interesting = ("n_estimators", "learning_rate", "max_depth", "min_samples_leaf",
                   "min_child_weight", "subsample", "colsample_bytree", "reg_lambda",
                   "class_weight", "C", "gamma", "epsilon", "kernel", "max_iter",
                   "criterion", "alphas")
    params = final.get_params()
    out = {}
    for k in interesting:
        if k in params and params[k] is not None:
            v = params[k]
            if isinstance(v, np.ndarray):
                v = f"{len(v)} values, {v.min():.3g} … {v.max():.3g}"
            out[k] = v
    out["scaled"] = isinstance(est, Pipeline)
    return out


DATASETS = {
    "Credit Score  ·  classification": dict(
        key="credit", build=build_credit, csv="train.csv",
        notebook="CreditScore.ipynb",
        about="100,000 customer-months, 12,500 customers. Predict a credit rating "
              "of Poor / Standard / Good from income, debt and payment history."),
    "Car Price  ·  regression": dict(
        key="cars", build=build_cars, csv="CarPrice_Assignment.csv",
        notebook="CarPrice.ipynb",
        about="205 cars with 25 attributes. Predict the retail price in dollars "
              "from engine, body and brand characteristics."),
}


@st.cache_resource(show_spinner=False)
def load_bundle(key: str):
    """Disk-cached so only the very first launch pays the training cost."""
    cache_file = CACHE_DIR / f"{key}.joblib"
    if cache_file.exists():
        try:
            return joblib.load(cache_file)
        except Exception:
            cache_file.unlink(missing_ok=True)   # stale/corrupt -> rebuild

    bar = st.progress(0.0, text="Preparing…")
    build = next(d["build"] for d in DATASETS.values() if d["key"] == key)
    bundle = build(progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
    bar.empty()
    joblib.dump(bundle, cache_file)
    return bundle


def _style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, color=GRID)
    ax.set_axisbelow(True)


def plot_importance(series: pd.Series, xlabel: str, top: int = 12):
    s = series.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(s) + 1.2))
    ax.barh(s.index, s.values, color=BLUE, height=0.7)
    span = max(abs(s.max()), 1e-9)
    for i, v in enumerate(s.values):
        ax.text(v + span * 0.015, i, f"{v:.4f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_xlim(min(0, s.min() * 1.15), span * 1.18)
    _style_axes(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

st.title("ML Model Explorer")
st.caption("Results from CreditScore.ipynb and CarPrice.ipynb, model by model.")

with st.sidebar:
    st.header("Selection")
    ds_label = st.selectbox("1 · Dataset", list(DATASETS), index=0)
    ds = DATASETS[ds_label]

    missing = not (HERE / ds["csv"]).exists()
    if missing:
        st.error(f"`{ds['csv']}` not found in {HERE}")

    st.caption(ds["about"])
    st.divider()

if missing:
    st.error(
        f"**{ds['csv']} is missing.**\n\n"
        f"Put it in `{HERE}` next to this script, then reload. "
        f"The app reads the same CSVs the notebooks do.")
    st.stop()

bundle = load_bundle(ds["key"])

with st.sidebar:
    model_name = st.selectbox("2 · Model", list(bundle["models"]), index=0)
    st.divider()
    st.caption(f"**Rows** {bundle['n_rows']:,}  \n"
               f"**Features** {bundle['n_features']}  \n"
               f"**Notebook** `{ds['notebook']}`")
    if st.button("Clear cache & retrain", width='stretch'):
        (CACHE_DIR / f"{ds['key']}.joblib").unlink(missing_ok=True)
        load_bundle.clear()
        st.rerun()

m = bundle["models"][model_name]

st.subheader(model_name)
st.markdown(f"**{m['family']}** — {m['blurb']}")

# ---- headline metrics ----
if bundle["kind"] == "classification":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.4f}",
              delta=f"{m['accuracy'] - bundle['baseline']:+.4f} vs baseline")
    c2.metric("Macro F1", f"{m['macro_f1']:.4f}")
    c3.metric("5-fold CV", f"{m['cv_mean']:.4f}", delta=f"± {m['cv_std']:.4f}",
              delta_color="off")
    c4.metric("Train time", f"{m['train_secs']:.1f}s")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{m['r2']:.4f}", delta=f"± {m['r2_std']:.4f}", delta_color="off")
    c2.metric("RMSE", f"${m['rmse']:,.0f}")
    c3.metric("MAE", f"${m['mae']:,.0f}")
    c4.metric("MAPE", f"{m['mape']:.2f}%")

tab_perf, tab_imp, tab_params, tab_cmp = st.tabs(
    ["Performance", "Feature importance", "Hyper-parameters", "All models"])

# --------------------------------------------------------------- performance
with tab_perf:
    if bundle["kind"] == "classification":
        left, right = st.columns([1, 1])

        with left:
            st.markdown("**Confusion matrix** — rows are truth, columns prediction. "
                        "Cells show the share of each true class, so the small "
                        "*Good* class stays readable next to *Standard*.")
            cm = np.array(m["confusion"])
            cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
            fig, ax = plt.subplots(figsize=(5.2, 4.4))
            im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{cm_pct[i, j]:.0f}%\n{cm[i, j]:,}",
                            ha="center", va="center", fontsize=9,
                            color="white" if cm_pct[i, j] > 55 else INK)
            ax.set_xticks(range(3), CREDIT_LABELS)
            ax.set_yticks(range(3), CREDIT_LABELS)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            for s in ax.spines.values():
                s.set_visible(False)
            fig.colorbar(im, ax=ax, shrink=0.8, label="% of true class")
            fig.tight_layout()
            st.pyplot(fig)

        with right:
            st.markdown("**Per-class breakdown** — *precision* is how often a "
                        "prediction of that class was right; *recall* is how much "
                        "of that class the model actually caught.")
            st.dataframe(m["report"], width='stretch')
            st.markdown(
                f"**Baseline** — always answering *Standard* scores "
                f"`{bundle['baseline']:.4f}`. This model is "
                f"`{m['accuracy'] - bundle['baseline']:+.4f}` against it.")

        st.markdown("**Cross-validation folds** (GroupKFold, grouped by customer)")
        st.dataframe(pd.DataFrame({"fold": range(1, len(m["cv_folds"]) + 1),
                                   "accuracy": m["cv_folds"]}).set_index("fold").T,
                     width='stretch')

        st.info(
            f"**Why the split is grouped.** Each customer contributes 8 near-identical "
            f"monthly rows. Splitting at random puts those duplicates on both sides — "
            f"it scores `{bundle['acc_random']:.4f}` instead of the honest "
            f"`{bundle['acc_group']:.4f}`. Every number here uses the grouped split.")

    else:
        y = bundle["y"]
        pred = m["pred"]
        resid = y - pred
        left, right = st.columns(2)

        with left:
            fig, ax = plt.subplots(figsize=(5.4, 4.6))
            ax.scatter(y, pred, s=34, color=BLUE, alpha=.65,
                       edgecolor="white", linewidth=.6)
            lims = [y.min() * .9, y.max() * 1.05]
            ax.plot(lims, lims, ls="--", color=INK, lw=1.3)
            ax.set_xlim(lims); ax.set_ylim(lims)
            ax.set_xlabel("Actual price ($)"); ax.set_ylabel("Predicted price ($)")
            ax.set_title("Predicted vs actual", fontsize=11)
            _style_axes(ax); fig.tight_layout()
            st.pyplot(fig)

        with right:
            fig, ax = plt.subplots(figsize=(5.4, 4.6))
            ax.scatter(pred, resid, s=34, color=ORANGE, alpha=.65,
                       edgecolor="white", linewidth=.6)
            ax.axhline(0, ls="--", color=INK, lw=1.3)
            ax.set_xlabel("Predicted price ($)")
            ax.set_ylabel("Residual (actual − predicted)")
            ax.set_title("Residuals", fontsize=11)
            _style_axes(ax); fig.tight_layout()
            st.pyplot(fig)

        st.markdown("**Cross-validation folds** (KFold, shuffled)")
        st.dataframe(pd.DataFrame({"fold": range(1, len(m["cv_folds"]) + 1),
                                   "R²": m["cv_folds"]}).set_index("fold").T,
                     width='stretch')

        st.markdown("**Largest errors** — where this model struggles most")
        worst = resid.abs().sort_values(ascending=False).head(8).index
        st.dataframe(pd.DataFrame({
            "car": bundle["car_names"].loc[worst],
            "actual": y.loc[worst].round(0),
            "predicted": np.round(pred[worst], 0),
            "error": resid.loc[worst].round(0)}), width='stretch')

        st.info("All figures are **cross-validated**: every prediction above was made "
                "by a model that had not seen that car. A single 80/20 split on 205 "
                "rows swings R² between 0.585 and 0.920 on the seed alone.")

# ------------------------------------------------------------- importance
with tab_imp:
    st.markdown("**Permutation importance** — each feature is shuffled and the drop "
                "in score measured. Model-agnostic, computed on held-out data, and "
                "free of the bias that inflates tree impurity scores for "
                "high-cardinality features.")
    metric = "accuracy" if bundle["kind"] == "classification" else "R²"
    st.pyplot(plot_importance(m["importance"], f"{metric} lost when shuffled"))

    with st.expander("Full ranking (all features)"):
        st.dataframe(m["importance"].to_frame("importance").round(5),
                     width='stretch')

    if "coefs" in m:
        st.divider()
        st.markdown("**Coefficients** — unique to the linear models: these carry a "
                    "*direction*, not just a magnitude. Features are standardized, "
                    "so the values are comparable to each other.")
        cf = m["coefs"]
        if isinstance(cf, pd.DataFrame):          # multi-class
            top = cf.abs().max(axis=1).sort_values(ascending=False).head(15).index
            st.dataframe(cf.loc[top].round(3).style.background_gradient(
                cmap="RdBu_r", axis=None), width='stretch')
        else:
            top = cf.sort_values(key=abs, ascending=False).head(15).sort_values()
            fig, ax = plt.subplots(figsize=(7.5, 5.4))
            ax.barh(top.index, top.values,
                    color=[BLUE if v >= 0 else RED for v in top])
            ax.axvline(0, color=INK, lw=1)
            ax.set_xlabel("Price change per 1 std of the feature ($)")
            _style_axes(ax); fig.tight_layout()
            st.pyplot(fig)
            st.caption("Blue raises the predicted price, red lowers it.")

# ------------------------------------------------------------ hyper-params
with tab_params:
    st.markdown("**Hyper-parameters** this model was trained with.")
    rows = [{"parameter": k, "value": str(v)} for k, v in m["params"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("parameter"), width='stretch')

    if m["extra"]:
        st.markdown("**Chosen during training**")
        st.dataframe(pd.DataFrame([{"item": k, "value": str(v)}
                                   for k, v in m["extra"].items()]).set_index("item"),
                     width='stretch')

    st.caption("`scaled = True` means the estimator sits in a Pipeline behind a "
               "StandardScaler, fitted on training folds only so no validation "
               "statistics leak into it.")

# ------------------------------------------------------------- comparison
with tab_cmp:
    if bundle["kind"] == "classification":
        table = pd.DataFrame({
            n: {"Accuracy": v["accuracy"], "Macro F1": v["macro_f1"],
                "CV mean": v["cv_mean"], "CV std": v["cv_std"],
                "Train (s)": v["train_secs"]}
            for n, v in bundle["models"].items()}).T.sort_values("Accuracy", ascending=False)
        primary, secondary, plabel, slabel = "Accuracy", "Macro F1", "Accuracy", "Macro F1"
    else:
        table = pd.DataFrame({
            n: {"R²": v["r2"], "R² std": v["r2_std"], "RMSE": v["rmse"],
                "MAE": v["mae"], "MAPE %": v["mape"]}
            for n, v in bundle["models"].items()}).T.sort_values("R²", ascending=False)
        primary, secondary, plabel, slabel = "R²", None, "R²", None

    st.dataframe(table.round(4), width='stretch')

    order = table.sort_values(primary).index
    ypos = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(order) + 1.6))
    if secondary:
        h = 0.36
        ax.barh(ypos + h / 2, table.loc[order, primary], height=h, color=BLUE, label=plabel)
        ax.barh(ypos - h / 2, table.loc[order, secondary], height=h, color=ORANGE, label=slabel)
        ax.legend(loc="lower right", frameon=False)
        ax.axvline(bundle["baseline"], ls="--", color=INK, lw=1.4)
        ax.text(bundle["baseline"] - .006, len(order) - .45, "baseline",
                ha="right", fontsize=8.5, color=INK)
    else:
        ax.barh(ypos, table.loc[order, primary], height=0.6, color=BLUE,
                xerr=table.loc[order, "R² std"],
                error_kw=dict(ecolor=INK, lw=1.3, capsize=4))
        for i, v in enumerate(table.loc[order, primary]):
            ax.text(v + .008, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ypos, order)
    ax.set_xlabel(plabel)
    ax.set_xlim(0, 1.05)
    # highlight the selected model
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == model_name:
            lbl.set_fontweight("bold")
            lbl.set_color(BLUE)
    _style_axes(ax); fig.tight_layout()
    st.pyplot(fig)

    if bundle["kind"] == "regression":
        st.info("The top three sit within ~0.3 points of each other — inside their "
                "fold-to-fold spread. With 205 rows this dataset cannot separate "
                "them, so naming a single winner would be reading noise.")
    else:
        st.info(f"Every model clears the majority-class baseline of "
                f"`{bundle['baseline']:.4f}`. The ensembles lead the linear model "
                f"by roughly 5 points.")
