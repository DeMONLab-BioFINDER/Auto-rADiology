#!/usr/bin/env python3
"""How many of our tau-PET subjects have post-mortem (ABC) data? Counts only.

Matches subject IDs between our demographics csv and a post-mortem file, within ONE cohort at a time
(ADNI to ADNI, NACC to NACC). It never matches across cohorts: that would be the record linking the data
use agreements do not allow.

Prints to the screen only. It writes no files and never prints an ID, so the output can be copied into
notes. Run it on Berzelius; the post-mortem data stays there.

Step 1 - look at the files (column names, number of rows, and the SHAPE of the IDs: digits shown as 9,
letters as A, e.g. "002_S_0413" -> "999_A_9999"), to choose the ID column and the ID rule:

    python analysis/dataset/postmortem_overlap.py --pm_file ../data/postmortem/<file>.csv --cohort ADNI

Step 2 - count the overlap:

    python analysis/dataset/postmortem_overlap.py --pm_file ../data/postmortem/<file>.csv --cohort ADNI \\
        --pm_id_col RID --id_rule adni_rid [--abc_cols NPBRAAK NPTHAL NPNEUR] [--run_dir <run>]

The NACC visit file (investigator_nacc*.csv) has a row per visit for EVERY participant, so keep only those
with an autopsy, or nearly everyone counts as overlap:

    python analysis/dataset/postmortem_overlap.py --pm_file ../data/postmortem/investigator_nacc69.csv \\
        --cohort NACC --pm_id_col NACCID --keep NACCAUTP=1 [--abc_cols NACCBRAA NPTHAL NACCNEUR NPADNC]

ID rules (applied to both sides, so both end up in the same form):
    exact     trimmed, upper case (e.g. NACC123456 on both sides)
    adni_rid  ADNI PTID "002_S_0413" -> 413; a plain number stays a number (RID)
    digits    all digits as one number ("NACC123456" -> 123456), for when one side has a prefix

With --abc_cols: how the overlapping subjects are spread over the values of each column (NACC-style codes
such as -4, 8 or 9 usually mean "not assessed"/"missing", so check the data dictionary).
With --run_dir: the overlap split into the run's training and held-out test sets.
With --braak_col: visual read x Braak stage, and read + / - x Braak V-VI (the autopsy standard a positive
flortaucipir read was validated against). No model involved, so train/test does not matter for this table.
With --braak_col and --oof_run / --test_run: the same for the model, using only predictions from a model that
never trained on the person (frozen model on its test set, CV out-of-fold on its training pool), plus a case
list without IDs (Braak stage, read, model, probability, confidence band). With --detail_cols as well: details
of every scan where the read or the model disagrees with Braak V-VI (SUVRs, clinical, chosen post-mortem codes).
With --write_ids FILE: our scan IDs (the `ID` column) of the overlap, written to FILE for
`run.py --force_test_ids` (a model with these people in the held-out test set). The IDs are only written to the
file, never printed: keep the file on Berzelius, next to demo.csv.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from analysis.common.centaur import CENTAUR_FTP_CTRZ2_SUVR
from analysis.common.paths import find_demo_csv, resolve_path

ADNI_PTID = re.compile(r"^\d{3}_S_(\d{1,5})$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pm_file", required=True, help="Post-mortem file (.csv, .tsv, .txt or .xlsx).")
    p.add_argument("--sheet", default=0, help="Sheet of an .xlsx file (name or number, default the first).")
    p.add_argument("--cohort", required=True, help="Our site name of this cohort, e.g. ADNI or NACC "
                                                    "(matched on the start of `site`, case ignored).")
    p.add_argument("--pm_id_col", default=None, help="Subject ID column in the post-mortem file. "
                                                     "Without it, only describes the files (step 1).")
    p.add_argument("--id_rule", choices=["exact", "adni_rid", "digits"], default="exact")
    p.add_argument("--demo_csv", default=None, help="Our demographics csv (default data/demo.csv).")
    p.add_argument("--demo_id_col", default="sID", help="Subject ID column in our csv (default sID).")
    p.add_argument("--abc_cols", nargs="*", default=[], help="Post-mortem columns to tabulate for the overlap.")
    p.add_argument("--keep", nargs="*", default=[], metavar="COL=VALUE",
                   help="Keep only post-mortem rows where COL equals VALUE, e.g. NACCAUTP=1 for the NACC visit file, "
                        "which has every participant, not only those with an autopsy.")
    p.add_argument("--run_dir", default=None, help="Run folder with splits/, to split the overlap by train/test.")
    p.add_argument("--oof_run", default=None, help="CV run folder with oof_predictions.csv (needs --braak_col): "
                                                   "model predictions for the training pool.")
    p.add_argument("--test_run", default=None, help="Frozen run folder (needs --braak_col): its held-out test "
                                                    "predictions, and its training pool to check the CV run against.")
    p.add_argument("--death_age_col", default=None, help="Age-at-death column (NPDAGE in ADNI, NACCDAGE in NACC; "
                                                         "needs --braak_col): years from scan to death = age at death "
                                                         "- our `age` (whole years at death, so about +-1 year).")
    p.add_argument("--detail_cols", nargs="*", default=[],
                   help="Post-mortem columns (raw codes) shown in the case details of every scan where the read or the "
                        "model disagrees with Braak V-VI, e.g. co-pathology (needs --oof_run/--test_run).")
    p.add_argument("--braak_col", default=None, help="Braak stage column (NPBRAAK in ADNI, NACCBRAA in NACC): "
                                                     "adds visual read x Braak stage and x Braak V-VI tables.")
    p.add_argument("--write_ids", default=None, metavar="FILE",
                   help="Write our scan IDs (column ID) of the overlap to FILE (csv), for run.py --force_test_ids. "
                        "Only the count is printed. Keep the file on Berzelius.")
    return p.parse_args()


def read_table(path: Path, sheet, columns=None) -> pd.DataFrame:
    """Reads only `columns` (all if None): the NACC file has hundreds of columns and a row per visit."""
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        sheet = int(sheet) if str(sheet).isdigit() else sheet
        try:
            return pd.read_excel(path, sheet_name=sheet, dtype=str, usecols=columns)
        except ImportError:
            raise SystemExit("Reading .xlsx needs openpyxl (conda install openpyxl), or save the sheet as .csv.")
    sep = "\t" if suffix in (".tsv", ".txt") else ","
    return pd.read_csv(path, sep=sep, dtype=str, low_memory=False, usecols=columns)


def id_shape(value) -> str:
    """The form of an ID without the ID: digits -> 9, letters -> A, the rest kept."""
    if pd.isna(value):
        return "<missing>"
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", str(value).strip()))


def print_shapes(series: pd.Series, label: str, top: int = 5):
    shapes = series.map(id_shape).value_counts()
    print(f"  {label}: {len(series)} values, {series.nunique()} unique; ID shapes (count):")
    for shape, n in shapes.head(top).items():
        print(f"      {shape:<20} {n}")
    if len(shapes) > top:
        print(f"      ... {len(shapes) - top} other shapes")


def normalise(series: pd.Series, rule: str) -> pd.Series:
    def one(value):
        if pd.isna(value):
            return None
        s = str(value).strip().upper()
        if s in ("", "NAN", "NA"):
            return None
        if s.endswith(".0") and s[:-2].isdigit():   # numbers read from Excel as 413.0
            s = s[:-2]
        if rule == "exact":
            return s
        if rule == "adni_rid":
            m = ADNI_PTID.match(s)
            if m:
                return str(int(m.group(1)))
            return str(int(s)) if s.isdigit() else None
        digits = re.sub(r"\D", "", s)               # rule == "digits"
        return str(int(digits)) if digits else None
    return series.map(one)


def describe(header: list, ours: pd.DataFrame, args):
    print(f"\nPost-mortem file: {len(header)} columns")
    print("  columns: " + ", ".join(map(str, header)))
    id_like = [c for c in header if re.fullmatch(r"(NACC)?ID|RID|PTID|.*SUBJ.*", str(c), re.I)]
    pm = read_table(Path(args.pm_file), args.sheet, id_like) if id_like else pd.DataFrame()
    print(f"  rows: {len(pm)}" if id_like else "  (no ID-like column found; pick one from the list)")
    for c in id_like:
        print_shapes(pm[c], f"column {c}")
    print(f"\nOur csv, {args.cohort} only:")
    print_shapes(ours[args.demo_id_col], f"column {args.demo_id_col}")
    print("\nNext: rerun with --pm_id_col <column> and the --id_rule that turns both sides into the same shape.")


def split_ids(run_dir: Path) -> dict[str, set]:
    out = {}
    for name in ("train", "test"):
        f = run_dir / "splits" / f"{name}_subjects.csv"
        if f.exists():
            out[name] = set(pd.read_csv(f, usecols=["ID"])["ID"].astype(str))
    return out


def count(header: list, ours: pd.DataFrame, args):
    keep = [k.split("=", 1) for k in args.keep]
    if any(len(k) != 2 for k in keep):
        raise SystemExit("--keep takes COL=VALUE, e.g. NACCAUTP=1")
    wanted = ([args.pm_id_col] + [c for c, _ in keep] + ([args.braak_col] if args.braak_col else [])
              + ([args.death_age_col] if args.death_age_col else []))
    for c in args.detail_cols:
        if c not in header:
            print(f"  note: {c} (--detail_cols) is not a column of the post-mortem file")
    details = [c for c in args.detail_cols if c in header and c not in wanted]
    missing = [c for c in wanted if c not in header]
    if missing:
        raise SystemExit(f"Not columns of the post-mortem file: {', '.join(missing)}")
    abc = [c for c in args.abc_cols if c in header]
    for c in args.abc_cols:
        if c not in header:
            print(f"  note: {c} is not a column of the post-mortem file")
    pm = read_table(Path(args.pm_file), args.sheet, list(dict.fromkeys(wanted + abc + details)))
    for col, value in keep:
        n_before = pm[col].pipe(len)
        pm = pm[pm[col].astype(str).str.strip().str.removesuffix(".0") == value.strip()]
        print(f"  --keep {col}={value}: {len(pm)} of {n_before} post-mortem rows kept")
    pm = pm.assign(_key=normalise(pm[args.pm_id_col], args.id_rule))
    ours = ours.assign(_key=normalise(ours[args.demo_id_col], args.id_rule))
    for label, df in (("post-mortem file", pm), (f"our {args.cohort} rows", ours)):
        n_bad = df["_key"].isna().sum()
        if n_bad:
            print(f"  note: {n_bad} IDs in the {label} could not be read with --id_rule {args.id_rule}")

    pm_subjects = set(pm["_key"].dropna())
    our_subjects = set(ours["_key"].dropna())
    both = pm_subjects & our_subjects
    hit = ours[ours["_key"].isin(both)]

    print(f"\n{args.cohort}: overlap with the post-mortem file (ID rule: {args.id_rule})")
    print(f"  post-mortem file      {len(pm)} rows, {len(pm_subjects)} subjects")
    print(f"  our {args.cohort:<17} {len(ours)} scans, {len(our_subjects)} subjects")
    print(f"  in both               {len(both)} subjects, {len(hit)} of our scans")
    if not both:
        print("  No overlap. Check the ID shapes (run without --pm_id_col) before concluding there is none.")
        return
    if args.write_ids:
        Path(args.write_ids).parent.mkdir(parents=True, exist_ok=True)
        hit[["ID"]].drop_duplicates().to_csv(args.write_ids, index=False)
        print(f"  wrote {hit['ID'].nunique()} scan IDs to {args.write_ids} (not printed; keep the file on Berzelius)")
    dup = pm[pm["_key"].isin(both)]["_key"].value_counts()
    if (dup > 1).any():
        print(f"  note: {(dup > 1).sum()} overlapping subjects have more than one post-mortem row")

    if "visual_read" in hit.columns:
        reads = pd.to_numeric(hit["visual_read"], errors="coerce").map({0: "read -", 1: "read +"}).fillna("no read")
        print("  our overlapping scans by visual read: "
              + ", ".join(f"{k} {v}" for k, v in reads.value_counts().sort_index().items()))

    if args.run_dir:
        sets = split_ids(Path(args.run_dir))
        if not sets:
            print(f"  (no splits/train_subjects.csv or test_subjects.csv in {args.run_dir})")
        for name, ids in sets.items():
            in_set = hit[hit["ID"].astype(str).isin(ids)]
            print(f"  in the run's {name:<5} set: {in_set['_key'].nunique()} subjects, {len(in_set)} scans")

    pm_hit = pm[pm["_key"].isin(both)].drop_duplicates("_key")
    for col in abc:
        counts = pm_hit[col].fillna("<blank>").value_counts().sort_index()
        print(f"\n  {col} among the {len(pm_hit)} overlapping subjects (value: n):")
        print("      " + ", ".join(f"{k}: {v}" for k, v in counts.items()))

    if args.braak_col:
        scans = read_vs_braak(pm[pm["_key"].isin(both)], hit, args.braak_col, args.death_age_col)
        if args.oof_run or args.test_run:
            model_vs_braak(scans, args, pm[pm["_key"].isin(both)])


BRAAK_NAMES = {0: "0", 1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}


def years_to_death(pm_both: pd.DataFrame, hit: pd.DataFrame, death_age_col: str) -> pd.Series:
    """Years from scan to death per scan: age at death (post-mortem file) - age at scan (our `age`).
    Ages at death outside 40-120 are treated as missing codes (e.g. NACC -4, 888, 999)."""
    death = pd.to_numeric(pm_both[death_age_col], errors="coerce").where(lambda a: a.between(40, 120))
    death = death.groupby(pm_both["_key"]).max()
    years = hit["_key"].map(death) - pd.to_numeric(hit["age"], errors="coerce")
    known = years.dropna()
    print(f"\n  Years from scan to death ({death_age_col} - age at scan; about +-1 year), {len(known)} of {len(hit)} scans:")
    if len(known):
        print(f"      median {known.median():.1f}, range {known.min():.1f} to {known.max():.1f}; "
              f"< 0 (death before scan, so check the ages): {(known < -1).sum()}")
    return years


def read_vs_braak(pm_both: pd.DataFrame, hit: pd.DataFrame, braak_col: str, death_age_col: str | None = None):
    """Visual read against Braak stage at autopsy, per scan. Braak V-VI is the autopsy standard a positive
    flortaucipir read was validated against (FDA approval study). Codes outside 0-6 = not assessed."""
    stage = pd.to_numeric(pm_both[braak_col], errors="coerce").where(lambda s: s.between(0, 6))
    per_subject = stage.groupby(pm_both["_key"]).agg(["nunique", "max"])
    n_differ = (per_subject["nunique"] > 1).sum()
    if n_differ:
        print(f"\n  note: {n_differ} subjects have different {braak_col} values in different rows; the highest is used")
    braak = per_subject["max"]

    scans = hit.assign(_braak=hit["_key"].map(braak),
                       _read=pd.to_numeric(hit["visual_read"], errors="coerce").map({0: "read -", 1: "read +"}))
    scans = scans[scans["_read"].notna()]
    if death_age_col:
        scans["_years"] = years_to_death(pm_both, scans, death_age_col)
    stage_label = scans["_braak"].map(BRAAK_NAMES).fillna("not assessed")
    order = [v for v in list(BRAAK_NAMES.values()) + ["not assessed"] if v in set(stage_label)]

    print(f"\n  Visual read x Braak stage ({braak_col}), scans:")
    by_stage = pd.crosstab(scans["_read"], stage_label).reindex(index=["read -", "read +"], columns=order, fill_value=0)
    print(_indent(by_stage))

    known = scans[scans["_braak"].notna()]
    group = known["_braak"].ge(5).map({True: "Braak V-VI", False: "Braak 0-IV"})
    table = pd.crosstab(known["_read"], group).reindex(index=["read -", "read +"],
                                                         columns=["Braak 0-IV", "Braak V-VI"], fill_value=0)
    agree = table.loc["read -", "Braak 0-IV"] + table.loc["read +", "Braak V-VI"]
    print(f"\n  Visual read x Braak V-VI ({len(known)} scans with a Braak stage):")
    print(_indent(table))
    print(f"  read agrees with Braak V-VI vs 0-IV: {agree} of {len(known)}")
    print(f"    read + with Braak 0-IV: {table.loc['read +', 'Braak 0-IV']}   "
          f"read - with Braak V-VI: {table.loc['read -', 'Braak V-VI']}")
    return scans


def load_unseen_predictions(args) -> pd.DataFrame:
    """One prediction per scan from a model that never trained on it: the frozen run's held-out test predictions
    (--test_run), and for the training pool the CV run's out-of-fold predictions (--oof_run; each scan predicted
    by the fold model that left it out). The CV only covers the training pool, so the two do not overlap."""
    parts = []
    if args.test_run:
        run = Path(args.test_run)
        f = run / "validation" / "Gothenburg" / "Test_Gothenburg_results.csv"
        if not f.exists():
            f = run / "evaluation" / "Gothenburg" / "Eval_Gothenburg_results.csv"
        if not f.exists():
            raise SystemExit(f"No held-out test predictions in {run}/validation/Gothenburg or evaluation/Gothenburg")
        parts.append(pd.read_csv(f)[["ID_ind", "prob", "pred"]].assign(source="frozen model, test set"))
    if args.oof_run:
        f = Path(args.oof_run) / "oof_predictions.csv"
        if not f.exists():
            raise SystemExit(f"No oof_predictions.csv in {args.oof_run}")
        parts.append(pd.read_csv(f)[["ID_ind", "prob", "pred"]].assign(source="CV out-of-fold"))
        check_same_pool(pd.read_csv(f)["ID_ind"], args.test_run)
    preds = pd.concat(parts, ignore_index=True)
    preds["ID_ind"] = preds["ID_ind"].astype(str)
    if preds["ID_ind"].duplicated().any():
        raise SystemExit(f"{preds['ID_ind'].duplicated().sum()} scans have predictions in both runs: "
                         "the CV run does not use the frozen run's training pool")
    return preds


def check_same_pool(oof_ids: pd.Series, test_run):
    """The out-of-fold predictions only stand in for the frozen model if the CV ran on the same training pool."""
    if not test_run:
        print("\n  note: without --test_run, cannot check that the CV run used the frozen model's training pool")
        return
    f = Path(test_run) / "splits" / "train_subjects.csv"
    if not f.exists():
        print(f"\n  note: no {f.name} in the frozen run, cannot check the CV run's training pool")
        return
    train = set(pd.read_csv(f, usecols=["ID"])["ID"].astype(str))
    oof = set(oof_ids.astype(str))
    print(f"\n  CV run vs frozen model's training pool: {len(oof & train)} scans in both, "
          f"{len(oof - train)} only in the CV run, {len(train - oof)} only in the frozen training pool")
    if oof != train:
        print("  WARNING: not the same training pool; the out-of-fold predictions may come from another split or recipe")


def confidence_band(prob: float) -> str:
    """The pre-specified bands of the confidence analysis (Oct 2026)."""
    if prob >= 0.9 or prob <= 0.1:
        return "confident"
    if 0.3 <= prob <= 0.7:
        return "uncertain"
    return "moderate"


def model_vs_braak(scans: pd.DataFrame, args, pm_both: pd.DataFrame):
    preds = load_unseen_predictions(args)
    df = scans.assign(ID_ind=scans["ID"].astype(str)).merge(preds, on="ID_ind", how="left")
    missing = df["prob"].isna().sum()
    print(f"\n  Model predictions (never trained on the person): "
          + ", ".join(f"{k} {v}" for k, v in df["source"].value_counts().items())
          + (f", none for {missing}" if missing else ""))
    df = df[df["prob"].notna() & df["_braak"].notna()].copy()
    if df.empty:
        return
    df["_model"] = df["pred"].astype(int).map({0: "model -", 1: "model +"})
    df["_path"] = df["_braak"].ge(5).map({True: "Braak V-VI", False: "Braak 0-IV"})

    table = pd.crosstab(df["_model"], df["_path"]).reindex(index=["model -", "model +"],
                                                           columns=["Braak 0-IV", "Braak V-VI"], fill_value=0)
    agree = table.loc["model -", "Braak 0-IV"] + table.loc["model +", "Braak V-VI"]
    print(f"\n  Model (prob > 0.5) x Braak V-VI ({len(df)} scans):")
    print(_indent(table))
    print(f"  model agrees with Braak V-VI vs 0-IV: {agree} of {len(df)}")

    both = pd.crosstab(df["_read"] + " / " + df["_model"], df["_path"]).reindex(
        index=[f"{r} / {m}" for r in ("read -", "read +") for m in ("model -", "model +")],
        columns=["Braak 0-IV", "Braak V-VI"], fill_value=0)
    print("\n  Read and model together x Braak V-VI:")
    print(_indent(both))

    df["_stage"] = df["_braak"].astype(int).map(BRAAK_NAMES)
    df["_band"] = df["prob"].map(confidence_band)
    cols = ["_stage", "_read", "_model", "prob", "_band"] + (["_years"] if "_years" in df.columns else []) + ["source"]
    cases = (df.sort_values(["_braak", "prob"])[cols]
               .rename(columns={"_stage": "Braak", "_read": "read", "_model": "model", "_band": "confidence",
                                "_years": "years to death"}))
    cases["prob"] = cases["prob"].round(3)
    if "years to death" in cases.columns:
        cases["years to death"] = cases["years to death"].round(1)
    print("\n  Every scan, by Braak stage (no IDs):")
    print("\n".join("      " + line for line in cases.to_string(index=False).splitlines()))

    case_details(df, pm_both, args.detail_cols)


DEMO_DETAIL = ["CL", "dx", "amyloid_status", "apoe", "CDR", "CDR_SB"]


def case_details(df: pd.DataFrame, pm_both: pd.DataFrame, detail_cols: list):
    """One block per scan where the read or the model disagrees with Braak V-VI: our SUVRs (with the CenTauR
    CTRz 2 cut-offs), clinical columns, and chosen post-mortem columns as raw codes. No IDs; age only as a
    5-year band (exact age + years to death would give the exact age at death)."""
    wrong = df[(df["_read"].str.endswith("+") != df["_braak"].ge(5)) | (df["_model"].str.endswith("+") != df["_braak"].ge(5))]
    if wrong.empty:
        print("\n  Case details: read and model agree with Braak V-VI in every scan")
        return
    first = pm_both.groupby("_key").first()
    print(f"\n  Case details: the {len(wrong)} scans where the read or the model disagrees with Braak V-VI (no IDs)")
    print("  (SUVR: value / CenTauR CTRz 2 cut-off; post-mortem columns as raw codes, see the data dictionary)")
    for n, (_, r) in enumerate(wrong.sort_values(["_braak", "prob"]).iterrows(), start=1):
        years = f", {r['_years']:.0f} y to death" if "_years" in r and pd.notna(r["_years"]) else ""
        print(f"\n    case {n}: Braak {r['_stage']}, {r['_read']}, {r['_model']} ({r['prob']:.3f}){years}")
        age = pd.to_numeric(r.get("age"), errors="coerce")
        if pd.notna(age):
            lo = int(age // 5 * 5)
            print(f"      age at scan     {lo}-{lo + 4}")
        suvr = [f"{reg} {float(r[reg]):.2f} / {cut:.2f}" for reg, cut in CENTAUR_FTP_CTRZ2_SUVR.items()
                if reg in r and pd.notna(pd.to_numeric(r[reg], errors="coerce"))]
        if suvr:
            print("      SUVR            " + ", ".join(suvr))
        clinical = [f"{c} {r[c]}" for c in DEMO_DETAIL if c in r and pd.notna(r[c])]
        if clinical:
            print("      clinical        " + ", ".join(clinical))
        if detail_cols and r["_key"] in first.index:
            post = [f"{c}={first.at[r['_key'], c]}" for c in detail_cols if c in first.columns]
            for i in range(0, len(post), 8):
                print(("      post-mortem     " if i == 0 else "                      ") + ", ".join(post[i:i + 8]))


def _indent(df: pd.DataFrame) -> str:
    df = df.rename_axis(index=None, columns=None)
    return "\n".join("      " + line for line in df.to_string().splitlines())


def main():
    args = parse_args()
    demo_path = resolve_path(args.demo_csv, find_demo_csv)
    if demo_path is None:
        raise SystemExit("No demographics csv found; pass --demo_csv.")
    demo = pd.read_csv(demo_path, dtype={args.demo_id_col: str})
    demo = demo.loc[:, ~demo.columns.astype(str).str.startswith("Unnamed")]
    if args.demo_id_col not in demo.columns:
        raise SystemExit(f"--demo_id_col {args.demo_id_col!r} is not a column of {demo_path.name}.")
    ours = demo[demo["site"].astype(str).str.upper().str.startswith(args.cohort.upper())]
    if ours.empty:
        sites = ", ".join(sorted(demo["site"].astype(str).unique()))
        raise SystemExit(f"No rows with site starting with {args.cohort!r}. Sites in the csv: {sites}")

    header = list(read_table(Path(args.pm_file), args.sheet).columns) if Path(args.pm_file).suffix.lower() in (".xlsx", ".xls") \
        else list(pd.read_csv(args.pm_file, sep="\t" if Path(args.pm_file).suffix.lower() in (".tsv", ".txt") else ",", nrows=0).columns)
    print(f"Our csv: {demo_path.name}; post-mortem file: {Path(args.pm_file).name}")
    if args.pm_id_col is None:
        describe(header, ours, args)
    else:
        count(header, ours, args)


if __name__ == "__main__":
    main()
