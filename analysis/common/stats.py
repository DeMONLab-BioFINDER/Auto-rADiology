"""Small statistics helpers (multiple testing, confidence intervals, agreement and regression summaries)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests


def fdr_bh(p_values: pd.Series) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (statsmodels), aligned with the input (NaN in -> NaN out).

    NaN inputs are excluded from the correction rather than carried through it: a test that could
    not be run (a subgroup with one level, an empty contingency column) must not change the
    adjustment for the tests that did run.
    """
    p_all = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(p_all), np.nan, dtype=float)
    valid = np.isfinite(p_all)
    if valid.any():
        out[valid] = multipletests(p_all[valid], method="fdr_bh")[1]
    return out


def add_fdr_columns(df: pd.DataFrame, group_keys: list[str]) -> pd.DataFrame:
    """Add BH-adjusted p-values (p_value_fdr_bh) and significant_fdr_0_05, corrected separately within each group_keys group."""
    if df.empty:
        return df
    out = df.copy()
    out["p_value_fdr_bh"] = np.nan
    out["significant_fdr_0_05"] = False

    for _, idx in out.groupby(group_keys, dropna=False).groups.items():
        pvals = pd.to_numeric(out.loc[idx, "p_value"], errors="coerce")
        if pvals.notna().sum() == 0:
            continue
        adjusted = fdr_bh(pvals)
        out.loc[idx, "p_value_fdr_bh"] = adjusted
        out.loc[idx, "significant_fdr_0_05"] = adjusted < 0.05

    return out


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for a proportion, as a (low, high) pair on the 0-1 scale.

    Preferred over the normal approximation for the small groups this analysis keeps running
    into (a site can contribute single-digit visual-read positives): it stays inside [0, 1]
    and is still sensible at k = 0 or k = n, where the Wald interval collapses to zero width.
    """
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000,
                     seed: int = 0) -> tuple[float, float, float]:
    """AUC with a percentile bootstrap 95% CI, as (auc, low, high).

    Bootstrap rather than DeLong for consistency with the kappa CIs in
    plot_discordant_findings.py - one resampling convention across the repo, and at these group
    sizes the two agree to about the second decimal anyway. Returns NaNs when a group has only
    one class present, where AUC is undefined (common for a small site's read-positive count).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return (np.nan, np.nan, np.nan)
    auc = roc_auc_score(y_true, y_prob)
    rng = np.random.default_rng(seed)
    boot = []
    for idx in rng.integers(0, len(y_true), size=(n_boot, len(y_true))):
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot.append(roc_auc_score(y_true[idx], y_prob[idx]))
    if not boot:
        return (auc, np.nan, np.nan)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (float(auc), float(lo), float(hi))


def compute_regression_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan, "pearson_r": np.nan, "bias": np.nan}

    error = y_pred - y_true
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    bias = float(np.mean(error))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1]) if n > 1 else np.nan

    return {"n": n, "mae": mae, "rmse": rmse, "r2": r2, "pearson_r": pearson_r, "bias": bias}


def compute_classification_stats_from_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    accuracy = (tp + tn) / n if n > 0 else np.nan
    balanced_accuracy = np.nanmean([sensitivity, specificity])
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan  # == PPV
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if precision and sensitivity and (precision + sensitivity) > 0 else np.nan)
    mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0 else np.nan

    return {
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": accuracy, "sensitivity": sensitivity, "specificity": specificity,
        "ppv": precision, "npv": npv,
        "balanced_accuracy": balanced_accuracy, "f1": f1, "mcc": mcc,
    }


def within_strata_permutation_test(values, covariate, strata, n_perm: int = 10000, seed: int = 0):
    """Is `values` associated with `covariate` once `strata` is accounted for?

    Used for "does CDR-SB matter beyond diagnosis": both are ranked, each is compared only against
    people in the same stratum (diagnosis), and the p-value comes from shuffling the covariate
    within each stratum - so a difference that diagnosis alone explains cannot make it
    significant. No model is fitted, so it copes with CDR-SB's pile of zeros and with a diagnosis
    group where the model happens to be right every time.

    Returns (statistic, p): the statistic is a within-stratum rank correlation (-1..1; positive =
    higher covariate goes with higher values), the p-value is two-sided.
    """
    a = stats.rankdata(np.asarray(values, dtype=float))
    c = stats.rankdata(np.asarray(covariate, dtype=float))
    codes = pd.factorize(pd.Series(strata).astype("string"))[0]
    a_c, c_c = a.copy(), c.copy()
    for s in np.unique(codes):
        idx = codes == s
        a_c[idx] -= a[idx].mean()
        c_c[idx] -= c[idx].mean()
    denom = np.sqrt((a_c ** 2).sum() * (c_c ** 2).sum())
    if denom == 0:
        return np.nan, np.nan
    observed = (a_c * c_c).sum() / denom

    rng = np.random.default_rng(seed)
    perms = np.empty((n_perm, len(c_c)))
    for s in np.unique(codes):
        idx = np.flatnonzero(codes == s)
        perms[:, idx] = rng.permuted(np.tile(c_c[idx], (n_perm, 1)), axis=1)
    null = perms @ a_c / denom
    p_value = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (n_perm + 1)
    return float(observed), float(p_value)
