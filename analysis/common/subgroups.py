"""Patient subgroups used across analyses (diagnosis groups, age bins, sex, APOE, ...)."""
import pandas as pd


def combine_dx_groups(s: pd.Series) -> pd.Series:
    """CU / MCI / AlzCS dem kept as is; every other diagnosis (e.g. DLB, FTD) -> "Other".
    A missing diagnosis stays missing rather than being counted as "Other"."""
    s = s.astype("string")
    s_norm = s.str.strip().str.lower()
    dx_map = {
        "cu": "CU",
        "mci": "MCI",
        "alzcs dem": "AlzCS dem",
    }
    out = s_norm.map(dx_map).fillna("Other").astype("string")
    out[s.isna()] = pd.NA
    return out


SUBGROUP_COLUMNS = [
    ("dx_grouped", "Diagnosis"),
    ("site", "Site"),
    ("gender", "Sex"),
    ("apoe", "APOE"),
    ("amyloid_status", "Amyloid status"),
    ("age_group", "Age group"),
    ("CDR", "CDR"),
]

_AGE_BIN_EDGES = [0, 60, 70, 80, 90, 200]
_AGE_BIN_LABELS = ["<60", "60-70", "70-80", "80-90", "90+"]


def bin_age_group(age: pd.Series) -> pd.Series:
    return pd.cut(pd.to_numeric(age, errors="coerce"), bins=_AGE_BIN_EDGES, labels=_AGE_BIN_LABELS, right=False)


SUBGROUP_MIN_LEVEL_N = 10  # a level below this is reported in the csv but not tested or plotted

# Levels reported in the csv but never tested or plotted, whatever their size. "Other" diagnosis is
# a mix of non-AD conditions (FTD, DLB, psychiatric, ...), so a difference driven by it cannot be
# read as a diagnosis effect - and the model saw too few such scans in training (~1%) to judge.
SUBGROUP_DESCRIBED_ONLY = {"_g_dx": ["Other"]}


def add_subgroup_columns(df: pd.DataFrame, female_code: float = 2) -> list[tuple[str, str, list]]:
    """Adds one categorical column per subgroup variable; returns [(column, display name, levels)].

    The list is fixed in advance and chosen so no two variables mostly describe the same people:
    diagnosis, sex, APOE e4, amyloid status, site. Cognitive status, CDR and cognitive x amyloid
    are deliberately absent - they largely repeat diagnosis, and testing them too would both
    inflate the FDR family and invite comparing overlapping groups as if they were separate.
    Age is not here either: each script tests it as a continuous number, never in bands.

    A variable is skipped when its source column is missing or it has a single level (e.g. site
    in a single-site external cohort such as AVID).
    """
    out = []

    def add(col, name, series, order):
        series = series.astype("string")
        df[col] = series
        present = set(series.dropna().unique())
        levels = [level for level in order if level in present]
        if len(levels) >= 2:
            out.append((col, name, levels))

    if "dx" in df.columns:
        dx = combine_dx_groups(df["dx"]).replace({"AlzCS dem": "AD dementia"})
        add("_g_dx", "Diagnosis", dx, ["CU", "MCI", "AD dementia"])  # "Other": see SUBGROUP_DESCRIBED_ONLY
    if "gender" in df.columns:
        sex = pd.to_numeric(df["gender"], errors="coerce")
        add("_g_sex", "Sex", sex.map(lambda v: pd.NA if pd.isna(v) else ("Female" if v == female_code else "Male")),
            ["Female", "Male"])
    if "apoe" in df.columns:
        apoe = pd.to_numeric(df["apoe"], errors="coerce")
        add("_g_apoe", "APOE ε4", apoe.map({0: "Non-carrier", 1: "Carrier"}), ["Non-carrier", "Carrier"])
    if "amyloid_status" in df.columns:
        amy = pd.to_numeric(df["amyloid_status"], errors="coerce")
        add("_g_amy", "Amyloid status", amy.map({0: "Aβ negative", 1: "Aβ positive"}),
            ["Aβ negative", "Aβ positive"])
    if "site" in df.columns:
        site = df["site"].astype("string")
        add("_g_site", "Site", site, sorted(site.dropna().unique()))
    return out


def report_missing_by_site(df: pd.DataFrame, col: str, label: str) -> None:
    """Print how many scans lack `col`, and name any site where it is missing for every scan
    (e.g. a cohort that never collected CDR-SB) - those sites silently drop out of that test."""
    missing = pd.to_numeric(df[col], errors="coerce").isna()
    if not missing.any():
        return
    msg = f"[note] {label}: missing for {int(missing.sum())}/{len(df)} scans, which are left out of that test"
    if "site" in df.columns:
        by_site = missing.groupby(df["site"].astype("string")).mean()
        absent = list(by_site[by_site == 1].index)
        if absent:
            msg += f" (no {label} at all for site: {', '.join(absent)})"
    print(msg)
