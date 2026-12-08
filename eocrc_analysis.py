"""
================================================================================
Sex and Socioeconomic Disparities in Early-Onset Colorectal Cancer:
A Two-Decade Transition Study (SEER 17, 2000–2023) — analysis code

Reproduces all cohort counts, tables and figures reported in the manuscript
and its supplementary material.

DATA
  SEER 17 registries (November 2024 submission), case listing exported from
  SEER*Stat as seereocrcupdated.csv. SEER data are available to approved users
  from the National Cancer Institute (https://seer.cancer.gov/data/) and cannot
  be redistributed; the variable list is given in README.md.

COHORT
  Ages 15–49, diagnosed 2000–2023, primary colorectal site (ICD-O-3 C18–C20),
  adenocarcinoma histology (8140–8490), malignant behaviour, death-certificate/
  autopsy-only cases excluded, survival time > 0 months.

MAIN ANALYSES
  Kaplan–Meier; unpenalized multivariable Cox models (sequential adjustment);
  1:1 propensity-score matching and IPTW; Fine–Gray competing-risk regression;
  interaction tests (likelihood-ratio); era comparison at a 5-year horizon;
  RMST and absolute survival differences; E-values; prespecified sensitivity
  analyses; joinpoint-style trend analysis of annual case counts.

SOFTWARE
  Python >= 3.9 (see requirements.txt) and R >= 4.0 with the 'survival'
  package (used only for the Fine–Gray model). Versions used for each run are
  written to <OUTDIR>/session_info.txt.

USAGE
  python3 eocrc_analysis.py [--input seereocrcupdated.csv] [--outdir outputs]
================================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import os
import subprocess
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

try:
    from lifelines import CoxPHFitter, KaplanMeierFitter, CoxTimeVaryingFitter
    from lifelines.statistics import (
        logrank_test, multivariate_logrank_test, proportional_hazard_test
    )
    from lifelines.utils import k_fold_cross_validation
    LIFELINES = True
except ImportError:
    print("lifelines not installed — install with: pip install lifelines")
    LIFELINES = False

# ── CONFIGURATION ────────────────────────────────────────────────────────────
import argparse, sys, platform
_ap = argparse.ArgumentParser(description="EO-CRC SEER analysis")
_ap.add_argument("--input", default="seereocrcupdated.csv")
_ap.add_argument("--outdir", default="outputs")
_args, _ = _ap.parse_known_args()
INPUT_CSV = _args.input
OUTDIR = _args.outdir
SEED = 42
np.random.seed(SEED)
os.makedirs(OUTDIR, exist_ok=True)

# ── SESSION INFO (software versions, for reproducibility) ────────────────────
def _session_info():
    import importlib
    lines = [f"python {sys.version.split()[0]} ({platform.platform()})"]
    for pkg in ["numpy", "pandas", "scipy", "statsmodels", "sklearn",
                "lifelines", "matplotlib", "openpyxl"]:
        try:
            lines.append(f"{pkg} {importlib.import_module(pkg).__version__}")
        except Exception:
            lines.append(f"{pkg} NOT INSTALLED")
    try:
        r = subprocess.run(["Rscript", "-e",
                            "cat(R.version.string, '\\n'); cat('survival', "
                            "as.character(packageVersion('survival')), '\\n')"],
                           capture_output=True, text=True)
        lines.append((r.stdout or r.stderr).strip())
    except Exception as e:
        lines.append(f"R not found: {e}")
    lines.append(f"input file: {INPUT_CSV}")
    lines.append(f"random seed: {SEED}")
    with open(f"{OUTDIR}/session_info.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("  " + "\n  ".join(lines))
_session_info()

# ── PALETTE ──────────────────────────────────────────────────────────────────
MALE   = "#1a3a5c"
FEMALE = "#c0392b"
C3     = "#1a6e3c"
C4     = "#e8a020"
C5     = "#7b2d8b"
BG     = "#f8f9fa"

# =============================================================================
# SECTION 1 — DATA LOADING & FEATURE ENGINEERING
# =============================================================================
print("=" * 70)
print("LOADING DATA")
print("=" * 70)

df = pd.read_csv(INPUT_CSV)
print(f"  Raw shape: {df.shape}")

# ── Outcome variables ─────────────────────────────────────────────────────────
df["time"]      = pd.to_numeric(df["Survival months"], errors="coerce")
df["css_death"] = (
    df["SEER cause-specific death classification"]
    == "Dead (attributable to this cancer dx)"
).astype(int)
df["other_death"] = (
    (df["Vital status recode (study cutoff used)"] == "Dead") &
    (df["css_death"] == 0)
).astype(int)
# OS: any death = event
df["os_event"] = (df["css_death"] | df["other_death"]).astype(int)
# NCSS: non-cancer death = event, cancer death = censored (competing risk proxy)
df["ncss_event"] = df["other_death"].astype(int)

# ── Age ───────────────────────────────────────────────────────────────────────
age_map = {
    "05-09 years": 7,  "10-14 years": 12, "15-19 years": 17,
    "20-24 years": 22, "25-29 years": 27, "30-34 years": 32,
    "35-39 years": 37, "40-44 years": 42, "45-49 years": 47,
}
df["age_num"] = df["Age recode with <1 year olds and 90+"].map(age_map)
df["age_group"] = pd.cut(
    df["age_num"], bins=[0, 29, 39, 49],
    labels=["15–29", "30–39", "40–49"]
)
# Under-35 flag (ages 15–34) — the ONLY definition of the "ultra-young" subgroup
df["under35"] = np.where(df["age_num"] <= 34, "<35", "35–49")
# Finer age bands for the categorical-age sensitivity model
df["age_cat"] = pd.cut(df["age_num"], bins=[0, 29, 34, 39, 44, 49],
                       labels=["15–29", "30–34", "35–39", "40–44", "45–49"]).astype(str)

# ── Primary site ──────────────────────────────────────────────────────────────
def classify_site(s):
    s = str(s).lower()
    if "rectum" in s or "rectosigmoid" in s: return "Rectum/Rectosigmoid"
    if "sigmoid" in s:                        return "Left colon"
    if any(x in s for x in ["cecum","ascending","hepatic","transverse"]): return "Right colon"
    if any(x in s for x in ["descending","splenic"]): return "Left colon"
    return "Other/NOS"

df["site_group"] = df["Primary Site - labeled"].apply(classify_site)
df["cvr"] = df["site_group"].apply(
    lambda x: "Rectum/Rectosigmoid" if x == "Rectum/Rectosigmoid" else "Colon"
)

# ── Stage: SEER summary stage (Localized / Regional / Distant), one system ──
# for all diagnosis years so that stage is comparable across eras. Priority:
#   1. a "Combined Summary Stage" column (SEER harmonised, 2004+), if exported
#   2. Summary Stage 2000 (1998–2017); for 2018+, Summary Stage 2018 or, if
#      absent, derivation from the Derived EOD 2018 T/N/M recodes (below)
def _cols_with(*kws):
    return [c for c in df.columns if all(k.lower() in c.lower() for k in kws)]

def _ss_label(v):
    s = str(v).lower()
    if "in situ" in s:   return "Unknown"   # should not occur after behavior filter
    if "localized" in s: return "Localized"
    if "regional" in s:  return "Regional"
    if "distant" in s:   return "Distant"
    return "Unknown"

STAGE_COLS_USED = []
_comb = _cols_with("combined summary stage")
_ss2000 = _cols_with("summary stage 2000")
_ss2018 = _cols_with("summary stage 2018")
df["stage"] = "Unknown"
if _comb:
    df["stage"] = df[_comb[0]].apply(_ss_label)
    STAGE_COLS_USED.append(_comb[0])
if _ss2000:
    m = df["stage"].eq("Unknown") & (df["Year of diagnosis"] <= 2017)
    df.loc[m, "stage"] = df.loc[m, _ss2000[0]].apply(_ss_label)
    STAGE_COLS_USED.append(_ss2000[0])
if _ss2018:
    m = df["stage"].eq("Unknown") & (df["Year of diagnosis"] >= 2018)
    df.loc[m, "stage"] = df.loc[m, _ss2018[0]].apply(_ss_label)
    STAGE_COLS_USED.append(_ss2018[0])

# 2018+: derive summary stage from Derived EOD 2018 T, N and M recodes using
# SEER Summary Stage 2018 rules for colon/rectum:
#   M1 (any)                      -> Distant
#   N1/N2 (incl. N1c) or T4a/T4b  -> Regional
#   T1–T3, N0, M0                 -> Localized
#   anything else (TX/NX/MX/T0/Tis/blank) -> Unknown
_T = _cols_with("eod 2018 t recode"); _N = _cols_with("eod 2018 n recode")
_M = _cols_with("eod 2018 m recode")
def _eod_stage(t, n, mm):
    t, n, mm = (str(x).strip().upper() for x in (t, n, mm))
    if mm.startswith("M1"):                      return "Distant"
    if not mm.startswith("M0"):                  return "Unknown"
    if n.startswith(("N1", "N2")):               return "Regional"
    if t.startswith("T4"):                       return "Regional"
    if n.startswith("N0") and t[:2] in ("T1", "T2", "T3"):
        return "Localized"
    return "Unknown"
if _T and _N and _M:
    m = df["stage"].eq("Unknown") & (df["Year of diagnosis"] >= 2018)
    df.loc[m, "stage"] = [_eod_stage(a, b, c) for a, b, c in
                          zip(df.loc[m, _T[0]], df.loc[m, _N[0]], df.loc[m, _M[0]])]
    STAGE_COLS_USED.append("Derived EOD 2018 T/N/M recodes (2018+)")
    _e = df[df["Year of diagnosis"] >= 2018]
    for c in (_T[0], _N[0], _M[0]):
        print(f"    {c}: {_e[c].astype(str).value_counts().head(12).to_dict()}")
print(f"  Stage columns used (in priority order): {STAGE_COLS_USED}")
if not (_comb or _ss2018 or (_T and _N and _M)):
    print("  *** WARNING: no Combined Summary Stage or Summary Stage 2018 column — "
          "cases diagnosed 2018+ will be stage Unknown. Re-export from SEER*Stat "
          "with 'Combined Summary Stage (2004+)'. ***")

unknown_pct = (df["stage"] == "Unknown").mean() * 100
print(f"  Stage unknown: {unknown_pct:.1f}%")

# ── Grade ─────────────────────────────────────────────────────────────────────
def simplify_grade(g):
    g = str(g).strip()
    if "Well"      in g: return "Grade I"
    if "Moderate"  in g: return "Grade II"
    if "Poorly"    in g: return "Grade III"
    if "Undiff"    in g: return "Grade IV"
    # 2018+ grade fields use codes 1–4 (9/blank = unknown)
    code = g.split()[0].upper().lstrip("G") if g else ""
    return {"1": "Grade I", "2": "Grade II", "3": "Grade III",
            "4": "Grade IV"}.get(code, "Unknown")

# Use Grade Recode where available; fill from Pathological grade (2018+)
df["grade"] = df["Grade Recode (thru 2017)"].apply(simplify_grade)
mask_unk = df["grade"] == "Unknown"
for _gcol in ["Grade Pathological (2018+)", "Grade Clinical (2018+)"]:
    if _gcol in df.columns:
        mask_unk = (df["grade"] == "Unknown") & (df["Year of diagnosis"] >= 2018)
        df.loc[mask_unk, "grade"] = df.loc[mask_unk, _gcol].apply(simplify_grade)
        print(f"    {_gcol} values (2018+): "
              f"{df.loc[df['Year of diagnosis'] >= 2018, _gcol].astype(str).value_counts().head(10).to_dict()}")

# ── Race / Ethnicity ──────────────────────────────────────────────────────────
def race_eth(row):
    if str(row.get("Origin recode NHIA (Hispanic, Non-Hisp)", "")) == "Spanish-Hispanic-Latino":
        return "Hispanic"
    r = str(row.get("Race recode (W, B, AI, API)", ""))
    if r == "White":                       return "NH White"
    if r == "Black":                       return "NH Black"
    if r == "Asian or Pacific Islander":   return "Asian/PI"
    return "Other"

df["race_eth"] = df.apply(race_eth, axis=1)

# ── Marital status ────────────────────────────────────────────────────────────
df["married"] = df["Marital status at diagnosis"].apply(
    lambda x: "Married" if x == "Married (including common law)"
    else ("Unknown" if x == "Unknown" else "Single/Other")
)

# ── Income ────────────────────────────────────────────────────────────────────
def income_cat(s):
    s = str(s)
    try:
        nums = [int(x.replace("$","").replace(",","").replace("+","").split("-")[0])
                for x in s.split() if x.startswith("$")]
        if not nums: 
            return "Unknown"
        v = nums[0]
        if v < 65000:  
            return "<$65k"
        if v < 85000:  
            return "$65–84k"
        if v < 100000: 
            return "$85–99k"
        return "≥$100k"
    except Exception:
        return "Unknown"

df["income"] = df["Median household income inflation adj to 2024"].apply(income_cat)

# Rural-Urban Continuum Code: labelled values are matched on "nonmetro" before
# "metro" (the former contains the latter); numeric RUCC 1–3 = metro, 4–9 = nonmetro.
def rurality_cat(x):
    s = str(x).lower()
    if "nonmetro" in s or "non-metro" in s: return "NonMetro"
    if "metro" in s:                        return "Metro"
    v = pd.to_numeric(x, errors="coerce")
    if pd.notna(v):
        return "Metro" if 1 <= v <= 3 else ("NonMetro" if 4 <= v <= 9 else "Unknown")
    return "Unknown"

df["rurality"] = df["Rural-Urban Continuum Code"].apply(rurality_cat)

# ── Treatment ─────────────────────────────────────────────────────────────────
# Surgery of primary site (1998–2022 field): 10–90 = surgery, 0 = none,
# 98/99/missing = unknown. Cases from 2023 use the 2023+ field (below).
def surg_cat(v):
    v = pd.to_numeric(v, errors="coerce")
    if pd.isna(v) or v in (98, 99): return "Unknown"
    return "Yes" if 10 <= v <= 90 else "No"

df["surgery"] = df["RX Summ--Surg Prim Site (1998-2022)"].apply(surg_cat)
# 2023+ surgery codes are alphanumeric (e.g. A000 none, A100–A900 surgery,
# A990 unknown); the leading letter is the coding-version prefix.
def surg2023_cat(v):
    s_ = str(v).strip().upper()
    if s_[:1].isalpha():
        s_ = s_[1:]
    n = pd.to_numeric(s_[:3], errors="coerce")
    if pd.isna(n) or n >= 980: return "Unknown"
    return "No" if n == 0 else "Yes"

_surg23 = [c for c in df.columns if "surg prim site" in c.lower() and "2023" in c]
if _surg23:
    m = df["surgery"].eq("Unknown") & (df["Year of diagnosis"] >= 2023)
    df.loc[m, "surgery"] = df.loc[m, _surg23[0]].apply(surg2023_cat)
    print(f"  2023+ surgery field used: {_surg23[0]}; values: "
          f"{df.loc[df['Year of diagnosis'] >= 2023, _surg23[0]].astype(str).value_counts().head(10).to_dict()}")
df["radiation"] = df["Radiation recode"].apply(
    lambda x: "Yes"
    if x not in ["None/Unknown","Refused (1988+)","Recommended, unknown if administered"]
    else "No"
)
df["chemo"] = df["Chemotherapy recode (yes, no/unk)"]

df["treatment_pattern"] = df.apply(lambda r:
    "Surg+Chemo" if (r["surgery"]=="Yes" and r["chemo"]=="Yes") else
    "Surg Only"  if (r["surgery"]=="Yes" and r["chemo"]!="Yes") else
    "Chemo Only" if (r["surgery"]=="No" and r["chemo"]=="Yes") else
    "Neither"    if r["surgery"]=="No" else
    "Surgery unknown", axis=1)

# ── Diagnosis era ──────────────────────────
df["era"] = pd.cut(
    df["Year of diagnosis"],
    bins=[1999, 2007, 2015, 2023],
    labels=["2000–07", "2008–15", "2016–23"]
)

# ── DATA-QUALITY CHECK: % Unknown by diagnosis year for derived variables ──
# Read this table BEFORE trusting any result. A jump in Unknown for 2018+
# (stage/grade) or 2023 (surgery) means a source field ends that year.
_dq = df.groupby("Year of diagnosis").apply(lambda g: pd.Series({
    "n": len(g),
    "stage_unknown_pct": (g["stage"] == "Unknown").mean() * 100,
    "grade_unknown_pct": (g["grade"] == "Unknown").mean() * 100,
    "surgery_unknown_pct": (g["surgery"] == "Unknown").mean() * 100,
    "income_unknown_pct": (g["income"] == "Unknown").mean() * 100,
    "nonmetro_pct": (g["rurality"] == "NonMetro").mean() * 100,
})).round(1)
_dq.to_csv(f"{OUTDIR}/QC_Unknown_by_Year.csv")
print("  QC — % Unknown by year (saved QC_Unknown_by_Year.csv):")
print(_dq.to_string())
print(f"  Rurality: {df['rurality'].value_counts().to_dict()}")

# =============================================================================
# SECTION 1B — STROBE-STYLE COHORT WATERFALL
#   Replicates, in code, each exclusion step shown in the cohort flow diagram:
#     Raw pull -> age 15-49 -> primary colorectal site (ICD-O-3 C18.0-C20.9)
#     -> adenocarcinoma histology (8140-8490) -> malignant behavior (excl.
#     in situ) -> known survival time & vital status -> Final analytic cohort
#
#   Column names for site/histology/behavior vary across SEER*Stat exports,
#   so each step below AUTO-DETECTS the relevant column by keyword search
#   and prints exactly what it matched. Verify the printed column name
#   against your actual export before trusting the counts — if detection
#   fails, the step is SKIPPED (not silently applied wrong) and flagged
#   clearly so the waterfall stays honest about what was actually filtered.
#
#   Every step's n and the excluded-n are written to
#   <OUTDIR>/Table_Cohort_Waterfall.csv in the same box-by-box order as
#   the flow diagram, so the numbers can be copied straight into the figure.
# =============================================================================
print("=" * 70)
print("SECTION 1B — Cohort Waterfall (STROBE-style)")
print("=" * 70)

waterfall = []  # list of dicts: step, n, n_excluded, excluded_reason, note

def _wf_add(step, d, note=""):
    n = len(d)
    prev_n = waterfall[-1]["n"] if waterfall else n
    waterfall.append({
        "Step": step, "n": n,
        "n_excluded_this_step": prev_n - n, "Note": note
    })
    excl = prev_n - n
    print(f"  {step:55s} n={n:>10,}" + (f"   (excluded {excl:,})" if waterfall.__len__() > 1 else ""))
    return d

def _find_col(candidates_keywords, exclude_keywords=None, label=""):
    """Search df.columns for the first column matching ALL keywords in one
    entry of candidates_keywords (case-insensitive substrings), skipping any
    column containing an exclude_keyword. Returns the column name or None."""
    exclude_keywords = exclude_keywords or []
    for col in df.columns:
        cl = col.lower()
        if any(ex.lower() in cl for ex in exclude_keywords):
            continue
        for kw_set in candidates_keywords:
            if all(kw.lower() in cl for kw in kw_set):
                print(f"    [{label}] auto-detected column: '{col}'")
                return col
    print(f"    [{label}] WARNING: no matching column found — this step will be SKIPPED.")
    return None

# ---- Step 0: raw pull (as loaded) --------------------------------------------
d0 = df.copy()
_wf_add(f"Raw SEER pull ({int(df['Year of diagnosis'].min())}-{int(df['Year of diagnosis'].max())})", d0)

# ---- Step 1: age 15-49 -------------------------------------------------------
d1 = d0[(d0["age_num"] >= 15) & (d0["age_num"] <= 49)].copy()
_wf_add("Age 15-49 years", d1)

# ---- Step 2: primary colorectal site (ICD-O-3 C18.0-C20.9) ------------------
site_code_col = _find_col(
    [["primary", "site"]], label="ICD-O-3 site code"
)
if site_code_col is not None:
    # Sanity check: confirm this column actually looks like ICD-O-3 codes
    # (e.g. "C180" or "C20.9-Rectum") before trusting it. This export stores
    # the code inside a labeled column, so we allow labeled columns when the
    # values themselves pass the code-pattern check.
    sample = d1[site_code_col].dropna().astype(str).str.upper().str.strip()
    looks_like_codes = len(sample) > 0 and sample.str.match(r"^C\d{2}").mean() > 0.5
    if not looks_like_codes:
        print(f"    [ICD-O-3 site code] '{site_code_col}' does not look like ICD-O-3 "
              f"codes (sample values don't match ^C\\d+) — falling back to text-label "
              f"match instead of trusting this column.")
        site_code_col = None

if site_code_col is not None:
    site_codes = d1[site_code_col].astype(str).str.upper().str.strip()
    is_crc = site_codes.str.match(r"^C1[89]|^C20")
    d2 = d1[is_crc].copy()
else:
    # Fallback: use the text-label classification already computed
    # (site_group != "Other/NOS"), which is colon/rectum-restrictive by
    # construction but is NOT a verified ICD-O-3 code match — flagged above.
    d2 = d1[d1["site_group"] != "Other/NOS"].copy()
    print("    Falling back to text-label site classification "
          "(site_group != 'Other/NOS') — NOT a verified ICD-O-3 code match.")
_wf_add("Primary colorectal cancer (ICD-O-3 C18.0-C20.9)", d2)

# ---- Step 3: adenocarcinoma histology (ICD-O-3 8140-8490) -------------------
hist_col = _find_col(
    [["hist", "icd"], ["histology", "type"], ["hist", "behav"]],
    label="histology code"
)
if hist_col is not None:
    hist_str = d2[hist_col].astype(str).str.extract(r"(\d{4})")[0]
    hist_num = pd.to_numeric(hist_str, errors="coerce")
    d3 = d2[(hist_num >= 8140) & (hist_num <= 8490)].copy()
else:
    d3 = d2.copy()
    print("    Histology column not found — histology restriction NOT applied; "
          "set HIST_COL manually below if your export has this field under a "
          "different name.")
_wf_add("Adenocarcinoma histology (ICD-O-3 8140-8490)", d3)

# ---- Step 4: malignant behavior (excludes in situ) ---------------------------
behav_col = _find_col([["behav"]], label="behavior code")
if behav_col is not None:
    behav_str = d3[behav_col].astype(str)
    is_malignant = (
        behav_str.str.contains("malignant", case=False, na=False) |
        behav_str.str.contains(r"\b3\b|/3", regex=True, na=False)
    ) & ~behav_str.str.contains("in situ", case=False, na=False)
    d4 = d3[is_malignant].copy()
else:
    d4 = d3.copy()
    print("    Behavior column not found — in-situ exclusion NOT applied; "
          "set BEHAV_COL manually below if your export has this field under a "
          "different name.")
_wf_add("Malignant behavior (excludes in situ)", d4)

# ---- Step 5: known survival time & vital status ------------------------------
d5 = d4.dropna(subset=["age_num", "time", "css_death"]).copy()
_wf_add("Known survival time & vital status", d5)
# Keep the zero-survival cases aside for the sensitivity analysis (Section 22)
df_with_zero = d5.copy()
# Autopsy-only / death-certificate-only cases (reported if field exported)
_rep = [c for c in df.columns if "reporting source" in c.lower()] or \
       [c for c in df.columns if c.lower() == "survival months flag"]
if _rep:
    _ao = d5[_rep[0]].astype(str).str.contains("autopsy|death certificate", case=False)
    print(f"    Autopsy/death-certificate-only cases ('{_rep[0]}'): {_ao.sum():,} "
          f"— excluded")
    d5 = d5[~_ao].copy()
    _wf_add("Exclude autopsy-only / death-certificate-only", d5)
    df_with_zero = df_with_zero[~_ao].copy()
else:
    print("    No 'Type of Reporting Source' column — cannot verify autopsy/DCO "
          "exclusion; these cases have survival time 0 and fall out at the next step.")
d5 = d5[d5["time"] > 0].copy()
_wf_add("Survival time > 0 months", d5)

df_clean = d5  # <-- this replaces the old 2-line "Clean analytic cohort" block

wf_df = pd.DataFrame(waterfall)
wf_df.to_csv(f"{OUTDIR}/Table_Cohort_Waterfall.csv", index=False)

print(f"\n  Final analytic cohort: n={len(df_clean):,}")
print(f"  Male:   {(df_clean['Sex']=='Male').sum():,}   "
      f"Female: {(df_clean['Sex']=='Female').sum():,}")
print(f"  CSS deaths:      {df_clean['css_death'].sum():,} ({df_clean['css_death'].mean()*100:.1f}%)")
# Median follow-up by the reverse Kaplan–Meier method (censoring as the event).
if LIFELINES:
    _rkm = KaplanMeierFitter().fit(df_clean["time"], 1 - df_clean["os_event"])
    MEDIAN_FU = _rkm.median_survival_time_
    FU_Q1, FU_Q3 = float(_rkm.percentile(0.75)), float(_rkm.percentile(0.25))
    print(f"  Follow-up IQR (reverse KM): {FU_Q1:.1f}–{FU_Q3:.1f} months")
    pd.DataFrame([{"median": MEDIAN_FU, "Q1": FU_Q1, "Q3": FU_Q3}]).to_csv(f"{OUTDIR}/Table_FollowUp_ReverseKM.csv", index=False)
    print(f"  Median follow-up (reverse KM): {MEDIAN_FU:.1f} months")
else:
    MEDIAN_FU = np.nan
print(f"  Saved: {OUTDIR}/Table_Cohort_Waterfall.csv")
print()
# =============================================================================
# SECTION 2 — HELPER FUNCTIONS
# =============================================================================

def km_plot(ax, df, group_col, time_col, event_col, colors, title,
            xlabel="Time (years)", ylabel="Survival Probability",
            at_risk=True):
    """Plot KM curves with CI and at-risk table on a given axes."""
    if not LIFELINES:
        ax.text(0.5, 0.5, "lifelines not installed", ha="center", va="center",
                transform=ax.transAxes)
        return

    kmf   = KaplanMeierFitter()
    groups = df[group_col].dropna().unique()
    legend_lines = []
    logrank_groups = []

    for i, grp in enumerate(sorted(groups, key=str)):
        mask = df[group_col] == grp
        n    = mask.sum()
        kmf.fit(df.loc[mask, time_col] / 12, df.loc[mask, event_col], label=str(grp))
        kmf.plot_survival_function(ax=ax, color=colors[i % len(colors)],
                                   ci_show=True, ci_alpha=0.12, linewidth=2)
        legend_lines.append(f"{grp} (n={n:,})")
        logrank_groups.append(mask)

    # Log-rank p-value (multivariate)
    try:
        result = multivariate_logrank_test(df[time_col] / 12, df[group_col], df[event_col])
        p = result.p_value
        p_str = f"p<0.001" if p < 0.001 else f"p={p:.3f}"
        ax.text(0.98, 0.96, f"Log-rank {p_str}", ha="right", va="top",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    except Exception:
        pass

    ax.set_title(title, fontweight="bold", fontsize=11, color=MALE)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.25)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)


# Explicit reference level for every categorical covariate (reported in the
# table footnotes).
REF = {
    "Sex": "Female", "sex_bin": "No", "race_eth": "NH White", "stage": "Localized",
    "grade": "Grade II", "cvr": "Colon", "surgery": "No", "chemo": "No/Unknown",
    "radiation": "No", "married": "Married", "income": "≥$100k",
    "era": "2000–07", "age_group": "40–49", "age_cat": "45–49",
    "under35": "35–49", "rurality": "Metro", "insurance": "Insured",
    "covid_era": "2017–2019 (Pre-COVID)",
}

def encode(df, covariates):
    """One-hot encode categorical covariates dropping the REF level (falls back
    to the most frequent level if REF is absent). Numeric columns pass through.
    Returns a float DataFrame with the same index as df."""
    out = []
    for c in covariates:
        s = df[c]
        if s.dtype.kind in "biuf":
            out.append(s.astype(float).rename(c))
            continue
        s = s.astype(str)
        d = pd.get_dummies(s, prefix=c, prefix_sep="_").astype(float)
        ref = REF.get(c)
        ref_col = f"{c}_{ref}" if ref is not None else None
        if ref_col not in d.columns:
            ref_col = f"{c}_{s.value_counts().idxmax()}"
        out.append(d.drop(columns=[ref_col]))
    return pd.concat(out, axis=1)


def fit_cox(df, covariates, event_col="css_death", time_col="time",
            penalizer=0.0, weights_col=None, cluster_col=None, robust=False):
    """Fit an (unpenalized by default) CoxPH model with explicit reference
    levels. Returns (cph, encoded_df) or (None, None)."""
    if not LIFELINES:
        return None, None
    extra = [c for c in [weights_col, cluster_col] if c]
    d0  = df[[time_col, event_col] + covariates + extra].dropna()
    X   = encode(d0, covariates)
    X   = X.loc[:, X.std() > 0]          # drop empty / constant dummies
    dfc = pd.concat([d0[[time_col, event_col] + extra], X], axis=1)
    cph = CoxPHFitter(penalizer=penalizer)
    try:
        cph.fit(dfc, duration_col=time_col, event_col=event_col,
                weights_col=weights_col, cluster_col=cluster_col,
                robust=robust or bool(weights_col) or bool(cluster_col),
                show_progress=False)
        return cph, dfc
    except Exception as e:
        print(f"  Cox error: {e}")
        return None, None



def _log_hr_axis(ax):
    """Hazard ratios on a log10 axis so HR 0.5 and 2.0 are equidistant from 1."""
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5]
    lo, hi = ax.get_xlim()
    ax.set_xlim(max(lo, 0.2), min(hi, 8))
    ax.set_xticks([t for t in ticks if 0.2 <= t <= 8])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())


def pretty(v):
    """Readable covariate label (with its reference level) for figures."""
    lab = {
        "age_num": "Age (per year)", "Sex_Male": "Male (vs female)",
        "cvr_Rectum/Rectosigmoid": "Rectum/rectosigmoid (vs colon)",
        "surgery_Yes": "Surgery (vs none)", "surgery_Unknown": "Surgery unknown (vs none)",
        "chemo_Yes": "Chemotherapy (vs none/unknown)", "radiation_Yes": "Radiation (vs none)",
        "married_Single/Other": "Single/other (vs married)",
        "married_Unknown": "Marital status unknown (vs married)",
    }
    if v in lab:
        return lab[v]
    for pre, ref in [("race_eth_", "NH White"), ("stage_", "localized"), ("grade_", "grade II"),
                     ("income_", "≥$100k"), ("era_", "2000–07"), ("age_cat_", "45–49")]:
        if v.startswith(pre):
            name = v[len(pre):]
            if pre == "stage_": name = f"{name} stage"
            if pre == "income_": name = f"County income {name}"
            if pre == "era_": name = f"Era {name}"
            if pre == "age_cat_": name = f"Age {name}"
            return f"{name} (vs {ref})"
    return v

def hr_table(cph):
    """Return a clean HR table from a fitted CoxPH model."""
    if cph is None:
        return pd.DataFrame()
    s = cph.summary
    return pd.DataFrame({
        "Variable":  s.index,
        "HR":        s["exp(coef)"],
        "CI_lo":     s["exp(coef) lower 95%"],
        "CI_hi":     s["exp(coef) upper 95%"],
        "p":         s["p"],
    }).assign(sig=lambda d: d["p"].apply(
        lambda p: "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
    ))


def _logit_unpenalized():
    """Effectively unpenalized logistic regression (C=1e12 works on every
    sklearn version; penalty=None is version-dependent)."""
    return LogisticRegression(C=1e12, max_iter=5000)


def propensity(df, treat_col, covariates):
    X = encode(df, covariates)
    y = (df[treat_col] == "Yes").astype(int)
    lr = _logit_unpenalized().fit(X, y)
    return lr.predict_proba(X)[:, 1]


def psm(df, treat_col, covariates, caliper_sd=0.2, seed=42):
    """
    1:1 nearest-neighbour matching WITHOUT replacement on the logit of the
    propensity score, caliper = caliper_sd x SD(logit PS) (Austin 2011).
    The smaller group is matched to the larger group. Treated units are
    processed in random order (seeded); each one takes the closest STILL-
    AVAILABLE control within the caliper.
    Returns the matched DataFrame with a '_pair' id column.
    """
    dfc = df.dropna(subset=covariates + [treat_col]).copy()
    ps = np.clip(propensity(dfc, treat_col, covariates), 1e-6, 1 - 1e-6)
    dfc["_ps"] = ps
    dfc["_lps"] = np.log(ps / (1 - ps))
    caliper = caliper_sd * dfc["_lps"].std()

    is_t = dfc[treat_col] == "Yes"
    # match from the smaller group into the larger group
    small, large = (dfc[is_t], dfc[~is_t]) if is_t.sum() <= (~is_t).sum() \
        else (dfc[~is_t], dfc[is_t])
    large_sorted = large.sort_values("_lps")
    lv = large_sorted["_lps"].values
    lidx = large_sorted.index.values
    available = np.ones(len(lv), dtype=bool)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(small))
    s_idx, l_idx = [], []
    for k in order:
        x = small["_lps"].iloc[k]
        pos = np.searchsorted(lv, x)
        # walk outward from pos to the nearest available control
        lo, hi = pos - 1, pos
        best = None
        while True:
            while lo >= 0 and not available[lo]:
                lo -= 1
            while hi < len(lv) and not available[hi]:
                hi += 1
            cands = [j for j in (lo, hi) if 0 <= j < len(lv)]
            if not cands:
                break
            j = min(cands, key=lambda j: abs(lv[j] - x))
            if abs(lv[j] - x) <= caliper:
                best = j
            break
        if best is not None:
            available[best] = False
            s_idx.append(small.index[k])
            l_idx.append(lidx[best])

    matched = pd.concat([dfc.loc[s_idx], dfc.loc[l_idx]])
    matched["_pair"] = np.concatenate([np.arange(len(s_idx))] * 2)
    print(f"    PSM {treat_col}: caliper = {caliper_sd} SD of logit PS = {caliper:.4f}; "
          f"{len(s_idx):,} matched pairs (of {len(small):,} in the smaller group; "
          f"{len(small) - len(s_idx):,} unmatched)")
    return matched


# =============================================================================
# SECTION 3 — FIGURE 1: ANNUAL TREND BY SEX (2000–2023)
# =============================================================================
print("=" * 70)
print("FIGURE 1 — Annual Incidence Trend")
print("=" * 70)

yr_sex = (df_clean.groupby(["Year of diagnosis", "Sex"])
          .size().unstack(fill_value=0))

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)

# Panel A: raw counts
ax = axes[0]
yrs = yr_sex.index
for sex, col in [("Male", MALE), ("Female", FEMALE)]:
    vals = yr_sex.get(sex, pd.Series(0, index=yrs))
    ax.fill_between(yrs, vals, alpha=0.12, color=col)
    ax.plot(yrs, vals, color=col, lw=2.5, marker="o", ms=4, label=sex)

ax.set_title("Annual EO-CRC Case Counts by Sex (2000–2023)", fontweight="bold", color=MALE)
ax.set_xlabel("Year of Diagnosis"); ax.set_ylabel("Case Count")
ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# Panel B: M:F ratio over time with COVID annotation
ax = axes[1]
male_counts = yr_sex.get("Male", pd.Series(0, index=yrs))
female_counts = yr_sex.get("Female", pd.Series(0, index=yrs))
ratio = male_counts / female_counts.replace(0, np.nan)
ax.plot(yrs, ratio, color=C5, lw=2.5, marker="s", ms=4)
ax.axhline(ratio.mean(), color=C5, ls="--", lw=1.5, alpha=0.6,
           label=f"Mean = {ratio.mean():.2f}")
ax.axvspan(2019.5, 2021.5, alpha=0.08, color="grey", label="COVID-19 period")
ax.set_title("Male-to-Female Case-Count Ratio Over Time\n(case counts, not population-based incidence rates)", fontweight="bold", color=MALE)
ax.set_xlabel("Year of Diagnosis"); ax.set_ylabel("M:F case-count ratio")
ax.legend(frameon=False, fontsize=9); ax.grid(axis="y", alpha=0.3)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

fig.suptitle("SEER EO-CRC 2000–2023 — Annual Case Counts",
             fontsize=14, fontweight="bold", color=MALE, y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig1_Annual_Trend.png", dpi=180, bbox_inches="tight")
plt.close()
print("  Fig1 saved")


# =============================================================================
# SECTION 4 — FIGURE 2: KM SURVIVAL CURVES (CSS, OS, NCSS)
#             Cancer-specific, overall and non-cancer survival
# =============================================================================
print("=" * 70)
print("FIGURE 2 — Survival Curves (CSS / OS / NCSS) by Sex")
print("=" * 70)

if LIFELINES:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)
    outcomes = [
        ("css_death",  "Cancer-Specific Survival (CSS)"),
        ("os_event",   "Overall Survival (OS)"),
        ("other_death","Non-Cancer Survival (NCSS)"),
    ]
    for ax, (evt, ttl) in zip(axes, outcomes):
        km_plot(ax, df_clean, "Sex", "time", evt,
                [FEMALE, MALE], ttl)

    # Print 1/3/5-year survival probabilities
    print("\n  Survival probabilities by sex:")
    kmf = KaplanMeierFitter()
    for sex in ["Male","Female"]:
        mask = df_clean["Sex"] == sex
        kmf.fit(df_clean.loc[mask,"time"], df_clean.loc[mask,"css_death"])
        t1  = kmf.predict(12)
        t3  = kmf.predict(36)
        t5  = kmf.predict(60)
        print(f"    {sex}: 1yr={t1:.3f}  3yr={t3:.3f}  5yr={t5:.3f} (CSS)")

    fig.suptitle("SEER EO-CRC — Survival by Sex (General Cohort)",
                 fontsize=14, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig2_Survival_Sex.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("  Fig2 saved")


# =============================================================================
# SECTION 5 — FIGURE 3: SURVIVAL BY STAGE & AGE GROUP
# =============================================================================
print("=" * 70)
print("FIGURE 3 — Survival by Stage and Age Group")
print("=" * 70)

if LIFELINES:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)

    km_plot(axes[0], df_clean[df_clean["stage"]!="Unknown"],
            "stage", "time", "css_death",
            [C3, C4, FEMALE, "grey"],
            "CSS by Tumour Stage\n(Unknown stage excluded from figure)")

    km_plot(axes[1], df_clean,
            "age_group", "time", "css_death",
            [FEMALE, C4, MALE],
            "CSS by Age Group")

    fig.suptitle("SEER EO-CRC — Survival by Stage and Age Group",
                 fontsize=14, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig3_Stage_Age_Survival.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("  Fig3 saved")


# =============================================================================
# SECTION 6 — FIGURE 4: SEX × DIAGNOSIS ERA
#             Is the survival gap between males and females narrowing over time?
# =============================================================================
print("=" * 70)
print("FIGURE 4 — Sex × Diagnosis Era")
print("=" * 70)

if LIFELINES:
    eras = ["2000–07", "2008–15", "2016–23"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)
    hr_by_era = []

    for ax, era in zip(axes, eras):
        sub = df_clean[df_clean["era"] == era]
        km_plot(ax, sub, "Sex", "time", "css_death",
                [FEMALE, MALE],
                f"CSS by Sex — Era {era}\n(n={len(sub):,})")
        # Add "Limited follow-up" annotation for 2016–23
        if era == "2016–23":
            ax.text(0.02, 0.98, "Limited follow-up", ha="left", va="top",
                    transform=ax.transAxes, fontsize=8, color="red",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        # Compute HR for this era
        if len(sub) > 100:
            cph_era, _ = fit_cox(sub, ["Sex"])
            if cph_era is not None:
                ht = hr_table(cph_era)
                sex_row = ht[ht["Variable"].str.contains("Male", case=False)]
                if not sex_row.empty:
                    hr_by_era.append({
                        "Era": era,
                        "HR": sex_row["HR"].iloc[0],
                        "CI_lo": sex_row["CI_lo"].iloc[0],
                        "CI_hi": sex_row["CI_hi"].iloc[0],
                        "p": sex_row["p"].iloc[0],
                        "n": len(sub),
                    })

    fig.suptitle("SEER EO-CRC — Sex Survival Gap by Diagnosis Era",
                 fontsize=13, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig4_Sex_Era_Interaction.png", dpi=180, bbox_inches="tight")
    plt.close()

    if hr_by_era:
        df_era = pd.DataFrame(hr_by_era)
        print("\n  Sex HR by era (Male vs Female, CSS):")
        print(df_era.to_string(index=False))
        df_era.to_csv(f"{OUTDIR}/Table_Era_HR.csv", index=False)
    print("  Fig4 saved")


# =============================================================================
# SECTION 7 — FIGURE 5: UNDER-35 SUBGROUP
#             Ultra-young survival analysis sex-stratified
# =============================================================================
print("=" * 70)
print("FIGURE 5 — Under-35 Subgroup")
print("=" * 70)

if LIFELINES:
    df_young = df_clean[df_clean["age_num"] <= 34].copy()
    df_older = df_clean[df_clean["age_num"] >= 35].copy()

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), facecolor=BG)

    # Row 1: <35 subgroup
    km_plot(axes[0,0], df_young, "Sex", "time", "css_death",
            [FEMALE, MALE],
            f"CSS by Sex — Age <35\n(n={len(df_young):,})")

    km_plot(axes[0,1], df_young, "stage", "time", "css_death",
            [C3, C4, FEMALE, "grey"],
            "CSS by Stage — Age <35")

    km_plot(axes[0,2], df_young, "treatment_pattern", "time", "css_death",
            [MALE, C3, FEMALE, C4],
            "CSS by Treatment — Age <35")

    # Row 2: 35–49 for comparison
    km_plot(axes[1,0], df_older, "Sex", "time", "css_death",
            [FEMALE, MALE],
            f"CSS by Sex — Age 35–49\n(n={len(df_older):,})")

    km_plot(axes[1,1], df_older, "stage", "time", "css_death",
            [C3, C4, FEMALE, "grey"],
            "CSS by Stage — Age 35–49")

    km_plot(axes[1,2], df_older, "treatment_pattern", "time", "css_death",
            [MALE, C3, FEMALE, C4],
            "CSS by Treatment — Age 35–49")

    fig.suptitle("EO-CRC — Ultra-Young (<35) vs Older (35–49) Subgroup Analysis\n"
                 "Ages 15–34 vs 35–49",
                 fontsize=13, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig5_UltraYoung_Subgroup.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Cox for <35
    cph_young, _ = fit_cox(df_young, ["Sex","stage","grade","cvr",
                                       "surgery","chemo","race_eth","married","income"])
    if cph_young:
        ht_y = hr_table(cph_young)
        print("\n  Cox HR (<35 subgroup):")
        print(ht_y[["Variable","HR","CI_lo","CI_hi","p","sig"]].to_string(index=False))
        ht_y.to_csv(f"{OUTDIR}/Table_Cox_Under35.csv", index=False)
    print("  Fig5 saved")


# =============================================================================
# SECTION 8 — FIGURE 6: SEX-STRATIFIED COX MODELS
# =============================================================================
print("=" * 70)
print("FIGURE 6 — Sex-Stratified Cox Forest Plot")
print("=" * 70)

COX_COVARIATES = [
    "age_num", "race_eth", "era", "stage", "grade",
    "cvr", "surgery", "chemo", "radiation", "married", "income"
    # Rurality (county-level) is reported descriptively in Table 1, not modelled
]

sex_hr = {}
if LIFELINES:
    for sex in ["Male","Female"]:
        sub  = df_clean[df_clean["Sex"] == sex]
        cph, enc = fit_cox(sub, COX_COVARIATES)
        if cph:
            sex_hr[sex] = hr_table(cph)
            print(f"\n  {sex} Cox (n={len(sub):,})  C={cph.concordance_index_:.3f}")
            # Print key rows
            for kw in ["stage","grade","surgery","chemo","era","race"]:
                rows = sex_hr[sex][sex_hr[sex]["Variable"].str.contains(kw, case=False)]
                for _, r in rows.iterrows():
                    print(f"    {r['Variable']:45s}  HR={r['HR']:.3f} "
                          f"[{r['CI_lo']:.3f}–{r['CI_hi']:.3f}]  {r['sig']}")

    # Side-by-side forest plot
    if "Male" in sex_hr and "Female" in sex_hr:
        m_res = sex_hr["Male"]
        f_res = sex_hr["Female"]
        # Align on common variables, exclude income_Unknown
        common = list(set(m_res["Variable"]) & set(f_res["Variable"]))
        common = [v for v in common if "income_Unknown" not in v]
        m_res  = m_res[m_res["Variable"].isin(common)].set_index("Variable")
        f_res  = f_res[f_res["Variable"].isin(common)].set_index("Variable")
        common_sorted = m_res.sort_values("HR").index

        fig, ax = plt.subplots(figsize=(10, max(8, len(common_sorted)*0.35)),
                               facecolor=BG)
        y = np.arange(len(common_sorted))
        offset = 0.18
        ax.errorbar(m_res.loc[common_sorted,"HR"], y+offset,
                    xerr=[m_res.loc[common_sorted,"HR"]-m_res.loc[common_sorted,"CI_lo"],
                          m_res.loc[common_sorted,"CI_hi"]-m_res.loc[common_sorted,"HR"]],
                    fmt="o", color=MALE, ms=5, capsize=3, label="Male", linewidth=1.2)
        ax.errorbar(f_res.loc[common_sorted,"HR"], y-offset,
                    xerr=[f_res.loc[common_sorted,"HR"]-f_res.loc[common_sorted,"CI_lo"],
                          f_res.loc[common_sorted,"CI_hi"]-f_res.loc[common_sorted,"HR"]],
                    fmt="^", color=FEMALE, ms=5, capsize=3, label="Female", linewidth=1.2)
        ax.axvline(1, color="red", ls="--", lw=1.2, alpha=0.7)
        _log_hr_axis(ax)
        ax.set_yticks(y); ax.set_yticklabels([pretty(v) for v in common_sorted], fontsize=8)
        ax.set_xlabel("Hazard Ratio (95% CI)", fontsize=11)
        ax.set_title("Sex-Stratified Cox Forest Plot — CSS\n"
                     "Male (circle) vs Female (triangle)",
                     fontweight="bold", color=MALE)
        ax.legend(frameon=False); ax.grid(axis="x", alpha=0.3)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/Fig6_SexStratified_Forest.png", dpi=180, bbox_inches="tight")
        plt.close()

        # Save tables
        for sex, res in sex_hr.items():
            res.to_csv(f"{OUTDIR}/Table_Cox_{sex}.csv", index=False)
    print("  Fig6 saved")


# =============================================================================
# SECTION 9 — FIGURE 7: PROPENSITY-SCORE MATCHING — MALE vs FEMALE
# =============================================================================
print("=" * 70)
print("FIGURE 7 — PSM: Male vs Female Matched Cohort")
print("=" * 70)

PSM_COVARIATES = [
    "age_num","race_eth","era","stage","grade",
    "cvr","surgery","chemo","radiation","married","income"
    # Rurality (county-level) is reported descriptively in Table 1, not modelled
]

if LIFELINES:
    df_clean["sex_bin"] = (df_clean["Sex"] == "Male").map({True:"Yes", False:"No"})
    matched_sex = psm(df_clean, "sex_bin", PSM_COVARIATES, caliper_sd=0.2)

    # Balance before vs after matching (SMD), Table S5
    def _smd_table(d, treat_col, covariates, label):
        X = encode(d, covariates)
        t = (d[treat_col] == "Yes").values
        rows = []
        for c in X.columns:
            x = X[c].values
            s = np.sqrt((x[t].var(ddof=1) + x[~t].var(ddof=1)) / 2)
            rows.append({"Covariate": c, label: (x[t].mean() - x[~t].mean()) / s if s > 0 else 0.0})
        return pd.DataFrame(rows)
    _b0 = _smd_table(df_clean.dropna(subset=PSM_COVARIATES), "sex_bin", PSM_COVARIATES, "SMD_before")
    _b1 = _smd_table(matched_sex, "sex_bin", PSM_COVARIATES, "SMD_after_PSM")
    psm_bal = _b0.merge(_b1, on="Covariate", how="outer")
    psm_bal.to_csv(f"{OUTDIR}/Table_PSM_Balance_SMD.csv", index=False)
    print(f"  PSM balance: max|SMD| before={psm_bal['SMD_before'].abs().max():.3f}  "
          f"after={psm_bal['SMD_after_PSM'].abs().max():.3f}  (Table_PSM_Balance_SMD.csv)")
    # How matching changed the target population: matched vs full cohort
    _pop = pd.DataFrame({
        "full_cohort_pct": encode(df_clean.dropna(subset=PSM_COVARIATES), PSM_COVARIATES).mean() * 100,
        "matched_cohort_pct": encode(matched_sex, PSM_COVARIATES).mean() * 100,
    }).round(1)
    # age_num is continuous: report its mean in years, not x100 like the binary levels
    if "age_num" in _pop.index:
        _pop.loc["age_num"] = [encode(df_clean.dropna(subset=PSM_COVARIATES), PSM_COVARIATES)["age_num"].mean().round(1),
                               encode(matched_sex, PSM_COVARIATES)["age_num"].mean().round(1)]
    _pop.to_csv(f"{OUTDIR}/Table_PSM_TargetPopulation.csv")

    # Append matched-cohort counts to the same STROBE-style waterfall file,
    # so the flow diagram's PSM boxes come from this run too, not a stale one.
    n_matched_total = len(matched_sex)
    n_matched_male = (matched_sex["sex_bin"] == "Yes").sum()
    n_matched_female = (matched_sex["sex_bin"] == "No").sum()
    wf_extra = pd.DataFrame([
        {"Step": "Propensity score matching (1:1) — total matched cohort",
         "n": n_matched_total, "n_excluded_this_step": "", "Note": ""},
        {"Step": "Matched male patients", "n": n_matched_male,
         "n_excluded_this_step": "", "Note": ""},
        {"Step": "Matched female patients", "n": n_matched_female,
         "n_excluded_this_step": "", "Note": ""},
    ])
    wf_path = f"{OUTDIR}/Table_Cohort_Waterfall.csv"
    if os.path.exists(wf_path):
        pd.concat([pd.read_csv(wf_path), wf_extra], ignore_index=True).to_csv(wf_path, index=False)
    else:
        wf_extra.to_csv(wf_path, index=False)
    print(f"  PSM matched cohort: total={n_matched_total:,}  "
          f"male={n_matched_male:,}  female={n_matched_female:,}  "
          f"(appended to {wf_path})")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)
    outcomes_psm = [
        ("css_death",  "CSS — Post-PSM"),
        ("os_event",   "OS — Post-PSM"),
        ("other_death","NCSS — Post-PSM"),
    ]
    matched_sex["Sex_label"] = matched_sex["sex_bin"].map({"Yes":"Male","No":"Female"})
    for ax, (evt, ttl) in zip(axes, outcomes_psm):
        km_plot(ax, matched_sex, "Sex_label", "time", evt,
                [FEMALE, MALE], ttl)

    fig.suptitle("EO-CRC — Survival After PSM (Male vs Female)\n"
                 "Matched-cohort survival across CSS, OS, and NCSS",
                 fontsize=13, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig7_PSM_Sex_Survival.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Post-PSM Cox: primary = sex only, robust SE clustered on matched
    # pair; secondary = additionally adjusted for the matching covariates
    # (doubly robust). Both unpenalized.
    psm_rows = []
    for lab, covs in [("PSM_sex_only_pair_clustered", ["sex_bin"]),
                      ("PSM_adjusted_pair_clustered", ["sex_bin"] + PSM_COVARIATES)]:
        cph_psm, _ = fit_cox(matched_sex, covs, cluster_col="_pair")
        if cph_psm:
            r = hr_table(cph_psm).assign(model=lab)
            psm_rows.append(r)
            sr = r[r["Variable"].str.contains("sex_bin")]
            print(f"  {lab}: HR male = {sr['HR'].iloc[0]:.3f} "
                  f"[{sr['CI_lo'].iloc[0]:.3f}–{sr['CI_hi'].iloc[0]:.3f}] p={sr['p'].iloc[0]:.2g}")
    if psm_rows:
        psm_res = pd.concat(psm_rows, ignore_index=True)
        psm_res.to_csv(f"{OUTDIR}/Table_Cox_PSM_Sex.csv", index=False)
    print("  Fig7 saved")


# =============================================================================
# SECTION 10 — FIGURE 8: STAGE-STRATIFIED CHEMOTHERAPY ANALYSIS
#              Fixes confounding-by-indication problem
# =============================================================================
print("=" * 70)
print("FIGURE 8 — Stage-Stratified Chemotherapy Analysis")
print("=" * 70)

if LIFELINES:
    stages_for_chemo = ["Localized", "Regional", "Distant"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)

    for ax, stg in zip(axes, stages_for_chemo):
        sub = df_clean[df_clean["stage"] == stg].copy()
        km_plot(ax, sub, "chemo", "time", "css_death",
                [C3, FEMALE],
                f"Chemo Effect within {stg} Stage\n(n={len(sub):,})",
                ylabel="CSS Probability")

    fig.suptitle("Chemotherapy Effect Stratified by Stage\n"
                 "(Stage-stratified analysis avoids confounding by indication)",
                 fontsize=13, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig8_Chemo_Stage_Stratified.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("  Fig8 saved")

    # Stage-stratified chemo Cox models
    chemo_hr_rows = []
    for stg in stages_for_chemo:
        sub = df_clean[df_clean["stage"] == stg].copy()
        # Adjusted Cox model within each stage
        cph_chemo, _ = fit_cox(sub, ["chemo", "Sex", "age_num", "race_eth", "era",
                                     "grade", "cvr", "surgery", "radiation",
                                     "married", "income"])
        if cph_chemo:
            hr_res = hr_table(cph_chemo)
            chemo_row = hr_res[hr_res["Variable"].str.contains("chemo", case=False)]
            if not chemo_row.empty:
                r = chemo_row.iloc[0]
                chemo_hr_rows.append({
                    "Stage": stg,
                    "HR": r["HR"],
                    "CI_lo": r["CI_lo"],
                    "CI_hi": r["CI_hi"],
                    "p": r["p"],
                    "n": len(sub)
                })
                print(f"    {stg}: HR={r['HR']:.3f} [{r['CI_lo']:.3f}–{r['CI_hi']:.3f}] p={r['p']:.4f} (n={len(sub):,})")
    
    if chemo_hr_rows:
        pd.DataFrame(chemo_hr_rows).assign(model="adjusted within stage").to_csv(f"{OUTDIR}/Table_Chemo_StageStratified_HR.csv", index=False)
        print("  Table_Chemo_StageStratified_HR.csv saved")


# =============================================================================
# SECTION 11 — FIGURE 9: COVID-19 ERA ANALYSIS (Temporal extension novel finding)
# =============================================================================
print("=" * 70)
print("FIGURE 9 — COVID-19 Disruption Analysis (2019–2023)")
print("=" * 70)

# Flag COVID period
df_clean["covid_era"] = df_clean["Year of diagnosis"].apply(
    lambda y: "2020–2023 (COVID + recovery)" if y >= 2020
    else ("2017–2019 (Pre-COVID)" if y >= 2017 else "2000–2016 (Historical)")
)

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)

# Panel A: Annual cases 2015–2023 by sex showing COVID dip
yr_recent = df_clean[df_clean["Year of diagnosis"] >= 2015]
yr_sex_r  = yr_recent.groupby(["Year of diagnosis","Sex"]).size().unstack(fill_value=0)
ax = axes[0]
for sex, col in [("Male", MALE), ("Female", FEMALE)]:
    vals = yr_sex_r.get(sex, pd.Series())
    ax.plot(yr_sex_r.index, vals, color=col, lw=2.5, marker="o", ms=5, label=sex)
ax.axvspan(2019.5, 2023.5, alpha=0.08, color="grey")
ax.text(2020, ax.get_ylim()[1]*0.9 if ax.get_ylim()[1] > 0 else 1,
        "COVID-19", ha="center", fontsize=9, color="grey")
ax.set_title("Annual Case Counts by Sex, 2015–2023", fontweight="bold", color=MALE)
ax.set_xlabel("Year"); ax.set_ylabel("Cases")
ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# Panel B: Remove stage analysis and show only case-count trend line
ax = axes[1]
yr_recent = df_clean[df_clean["Year of diagnosis"] >= 2015]
yr_counts = yr_recent.groupby("Year of diagnosis").size()
ax.plot(yr_counts.index, yr_counts.values, color=C5, lw=2.5, marker="s", ms=5)
ax.axvspan(2019.5, 2023.5, alpha=0.08, color="grey")
ax.text(2020, ax.get_ylim()[1]*0.9, "COVID-19", ha="center", fontsize=9, color="grey")
ax.set_title("Annual Case Counts, 2015–2023", fontweight="bold", color=MALE)
ax.set_xlabel("Year"); ax.set_ylabel("Cases")
ax.grid(axis="y", alpha=0.3)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

fig.suptitle("Annual EO-CRC Case Counts, 2015–2023 (shaded: 2020–2023)",
             fontsize=13, fontweight="bold", color=MALE)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig9_COVID_Era.png", dpi=180, bbox_inches="tight")
plt.close()
print("  Fig9 saved")


# =============================================================================
# SECTION 12 — FULL ADJUSTED COX MODEL + PUBLICATION-QUALITY FOREST PLOT
# =============================================================================
print("=" * 70)
print("FIGURE 10 — Full Adjusted Cox Forest Plot")
print("=" * 70)

if LIFELINES:
    cph_full, df_full = fit_cox(df_clean, COX_COVARIATES + ["Sex"])
    if cph_full:
        print(f"  Full model C-statistic: {cph_full.concordance_index_:.3f}")
        full_res = hr_table(cph_full)
        full_res.to_csv(f"{OUTDIR}/Table_Cox_Full.csv", index=False)

        # Publication-quality forest plot
        res = full_res.copy().sort_values("HR")
        # Remove income_Unknown row (only 6 patients)
        res = res[~res["Variable"].str.contains("income_Unknown")]
        fig, ax = plt.subplots(figsize=(11, max(9, len(res)*0.32)), facecolor=BG)
        y = np.arange(len(res))

        # Use single color for error bars
        ax.errorbar(res["HR"], y,
                    xerr=[res["HR"]-res["CI_lo"], res["CI_hi"]-res["HR"]],
                    fmt="o", color=MALE, ms=5, capsize=3, linewidth=1.2,
                    ecolor=MALE)
        ax.axvline(1, color="red", ls="--", lw=1.3, alpha=0.7, label="HR = 1")
        _log_hr_axis(ax)

        # Significance markers
        for i, (_, r) in enumerate(res.iterrows()):
            if r["sig"] in ["*","**","***"]:
                ax.text(r["CI_hi"]*1.03, i, r["sig"],
                        va="center", fontsize=8, color=MALE)

        ax.set_yticks(y); ax.set_yticklabels([pretty(v) for v in res["Variable"]], fontsize=8)
        ax.set_xlabel("Hazard Ratio (95% CI)", fontsize=10)
        ax.set_title(f"Full Adjusted Cox PH Model — Cancer-Specific Survival\n"
                     f"n={len(df_clean):,}  C-statistic={cph_full.concordance_index_:.3f}",
                     fontweight="bold", color=MALE)
        ax.grid(axis="x", alpha=0.3)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/Fig10_Forest_Full.png", dpi=180, bbox_inches="tight")
        plt.close()
        print("  Fig10 saved")

        # Proportional-hazards assumption diagnostics using scaled
        # Schoenfeld residuals. With this large cohort, very small departures
        # can be statistically significant; save the full table for
        # transparency rather than treating this as a binary pass/fail screen.
        try:
            ph = proportional_hazard_test(cph_full, df_full, time_transform="rank")
            ph_df = ph.summary.reset_index().rename(
                columns={"index": "Variable", "test_statistic": "PH_chisq", "p": "PH_p"}
            )
            ph_df["PH_p_FDR_BH"] = multipletests(ph_df["PH_p"], method="fdr_bh")[1]
            ph_df["PH_p_Holm"] = multipletests(ph_df["PH_p"], method="holm")[1]
            ph_df.to_csv(f"{OUTDIR}/Table_PH_Assumption_FullCox.csv", index=False)
            n_ph = int((ph_df["PH_p_FDR_BH"] < 0.05).sum())
            print(f"  PH diagnostics saved: Table_PH_Assumption_FullCox.csv "
                  f"({n_ph} covariates FDR<0.05)")
        except Exception as e:
            print(f"  PH diagnostics skipped: {e}")

        # Cross-validation. Run this after diagnostics because lifelines'
        # k_fold_cross_validation refits the supplied fitter object.
        try:
            cv_model = CoxPHFitter(penalizer=0.0)
            cv = k_fold_cross_validation(cv_model, df_full,
                                          duration_col="time",
                                          event_col="css_death", k=5,
                                          scoring_method="concordance_index",
                                          seed=SEED if "SEED" in dir() else 42)
            print(f"  5-fold CV concordance: {np.mean(cv):.3f} ± {np.std(cv):.3f}")
        except Exception as e:
            print(f"  CV skipped: {e}")


# =============================================================================
# SECTION 13 — BASELINE CHARACTERISTICS TABLE (CSV)
# =============================================================================
print("=" * 70)
print("TABLE 1 — Baseline Characteristics")
print("=" * 70)

def table1_row(df, var, categories=None, label=None):
    rows = []
    if categories is None:
        categories = sorted(df[var].dropna().unique())
    for cat in categories:
        n = (df[var] == cat).sum()
        pct = n / len(df) * 100
        rows.append({"Variable": label or var, "Category": str(cat),
                     "n": n, "pct": round(pct, 1)})
    return rows

rows = []
rows += [{"Variable":"Total","Category":"","n":len(df_clean),"pct":100.0}]
rows += table1_row(df_clean, "Sex", ["Male","Female"])
rows += table1_row(df_clean, "age_group", ["15–29","30–39","40–49"])
rows += table1_row(df_clean, "race_eth",
                   ["NH White","NH Black","Hispanic","Asian/PI","Other"])
rows += table1_row(df_clean, "married", ["Married","Single/Other","Unknown"])
rows += table1_row(df_clean, "income",
                   ["<$65k","$65–84k","$85–99k","≥$100k","Unknown"])
rows += table1_row(df_clean, "rurality", ["Metro","NonMetro","Unknown"])
rows += table1_row(df_clean, "stage", ["Localized","Regional","Distant","Unknown"])
rows += table1_row(df_clean, "grade",
                   ["Grade I","Grade II","Grade III","Grade IV","Unknown"])
rows += table1_row(df_clean, "cvr",
                   ["Colon","Rectum/Rectosigmoid"])
rows += table1_row(df_clean, "treatment_pattern",
                   ["Surg+Chemo","Surg Only","Chemo Only","Neither","Surgery unknown"])
rows += table1_row(df_clean, "era", ["2000–07","2008–15","2016–23"])

# Sex-stratified
for sex in ["Male","Female"]:
    sub = df_clean[df_clean["Sex"] == sex]
    for var, cats in [
        ("age_group",  ["15–29","30–39","40–49"]),
        ("stage",      ["Localized","Regional","Distant","Unknown"]),
        ("treatment_pattern", ["Surg+Chemo","Surg Only","Chemo Only","Neither","Surgery unknown"]),
    ]:
        for cat in cats:
            n   = (sub[var] == cat).sum()
            pct = n / len(sub) * 100
            rows.append({"Variable": f"{sex}_{var}", "Category": str(cat),
                         "n": n, "pct": round(pct,1)})

df_t1 = pd.DataFrame(rows)
df_t1.to_csv(f"{OUTDIR}/Table1_Baseline.csv", index=False)
print(f"  Table1 saved  ({len(rows)} rows)")


# =============================================================================
# SECTION 15 — FINE-GRAY SUBDISTRIBUTION HAZARD REGRESSION (competing risks)
#              Event of interest: css_death (SEER cause-specific death class.)
#              Competing event:   other_death (SEER "other cause of death")
#
#  Fit in R with survival::finegray() + coxph(weights = fgwt, cluster = id)
#  (Fine & Gray 1999; Therneau, 'compete' vignette of the survival package).
#  Reports subdistribution hazard ratios with cluster-robust 95% CIs.
# =============================================================================
print("=" * 70)
print("SECTION 15 — Fine-Gray Competing-Risk Regression")
print("=" * 70)

def fit_fine_gray(df, time_col, event_col, id_col, covariates, cause=1):
    """
    Fine-Gray subdistribution hazard model fit in R with
    survival::finegray() + coxph(weights = fgwt, cluster = id).
    df[event_col]: 0 = censored, 1 = cancer death, 2 = other-cause death.
    Covariates use the same explicit reference levels as the Cox models.
    """
    d0 = df[[time_col, event_col, id_col] + covariates].dropna()
    X = encode(d0, covariates)
    X = X.loc[:, X.std() > 0]
    safe = [f"fg_x{i}" for i in range(X.shape[1])]
    safe_to_orig = dict(zip(safe, X.columns))
    d = pd.concat([d0[[time_col, event_col, id_col]].reset_index(drop=True),
                   X.set_axis(safe, axis=1).reset_index(drop=True)], axis=1)
    # use R-safe column names
    d = d.rename(columns={id_col: "pid", time_col: "time_fg", event_col: "event_fg"})
    id_col, time_col, event_col = "pid", "time_fg", "event_fg"
    print("    Fitting Fine-Gray in R (survival::finegray + coxph, cluster-robust)...")
    with tempfile.TemporaryDirectory(dir=OUTDIR) as td:
        in_csv = os.path.join(td, "fg_in.csv")
        out_csv = os.path.join(td, "fg_out.csv")
        r_script = os.path.join(td, "fg.R")
        d.to_csv(in_csv, index=False)
        with open(r_script, "w") as f:
            f.write(f"""
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly=TRUE)
d <- read.csv(args[1], check.names=FALSE)
d$ev <- factor(d[["{event_col}"]], levels=c(0,1,2), labels=c("censor","cancer","other"))
d$tt <- d[["{time_col}"]]
covars <- c({",".join(repr(c) for c in safe)})
fg <- finegray(as.formula(paste("Surv(tt, ev) ~", paste(c(covars, "{id_col}"), collapse=" + "))),
               data=d, etype="cancer")
fit <- coxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~",
                              paste(covars, collapse=" + "), "+ cluster({id_col})")),
             data=fg, weights=fgwt)
s <- summary(fit)
out <- data.frame(Variable=rownames(s$coef), coef=s$coef[, "coef"],
                  sHR=s$conf.int[, "exp(coef)"], sHR_CI_lo=s$conf.int[, "lower .95"],
                  sHR_CI_hi=s$conf.int[, "upper .95"], p_robust=s$coef[, "Pr(>|z|)"])
write.csv(out, args[2], row.names=FALSE)
""")
        r_run = subprocess.run(["Rscript", r_script, in_csv, out_csv],
                               capture_output=True, text=True)
        r_output = (r_run.stdout or "") + (r_run.stderr or "")
        with open(f"{OUTDIR}/FineGray_R_fit_log.txt", "a") as logf:
            logf.write(f"--- Fine-Gray R fit ---\n{r_output}\n")
        if r_run.returncode != 0:
            raise RuntimeError(f"R Fine-Gray failed — see FineGray_R_fit_log.txt:\n{r_output[-1500:]}")
        hits = [w for w in ["infinite", "converge", "NaN"] if w.lower() in r_output.lower()]
        if hits:
            print(f"    *** R warnings {hits} — read FineGray_R_fit_log.txt ***")
        res = pd.read_csv(out_csv)
    res["Variable"] = res["Variable"].map(safe_to_orig).fillna(res["Variable"])
    res["inference_method"] = "R survival::finegray + coxph, cluster-robust"
    res["sig"] = res["p_robust"].apply(
        lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns")))
    return res


if LIFELINES:
    df_fg = df_clean.copy()
    # event coding required by fine_gray_expand: 0=censored,1=CSS death,2=other death
    df_fg["event_cr"] = np.select(
        [df_fg["css_death"] == 1, df_fg["other_death"] == 1],
        [1, 2], default=0
    )
    df_fg["_pt_id"] = np.arange(len(df_fg))

    try:
      fg_res = fit_fine_gray(
          df_fg, "time", "event_cr", "_pt_id", COX_COVARIATES + ["Sex"],
          cause=1
      )
    except Exception as e:
      print(f"  *** Fine-Gray FAILED, continuing without it: {str(e)[:300]}")
      fg_res = pd.DataFrame(columns=["Variable","sHR","sHR_CI_lo","sHR_CI_hi","p_robust","sig"])
    fg_res.to_csv(f"{OUTDIR}/Table_FineGray_CSS.csv", index=False)

    # Side-by-side: subdistribution HR vs cause-specific HR (both unpenalized)
    if os.path.exists(f"{OUTDIR}/Table_Cox_Full.csv"):
        cs = pd.read_csv(f"{OUTDIR}/Table_Cox_Full.csv").rename(columns={
            "HR": "cHR", "CI_lo": "cHR_CI_lo", "CI_hi": "cHR_CI_hi", "p": "p_cause_specific"})
        fg_res.merge(cs[["Variable", "cHR", "cHR_CI_lo", "cHR_CI_hi", "p_cause_specific"]],
                     on="Variable", how="left").to_csv(
            f"{OUTDIR}/Table_FineGray_vs_CauseSpecific.csv", index=False)
        print("  Saved Table_FineGray_vs_CauseSpecific.csv")

    # Forest plot: subdistribution HR. Skip it if CIs are missing; otherwise
    # a forest plot with no error bars can look more precise than it is.
    res_plot = fg_res.dropna(subset=["sHR_CI_lo", "sHR_CI_hi"]).copy()
    res_plot = res_plot[~res_plot["Variable"].str.contains("income_Unknown")]
    fig11_path = f"{OUTDIR}/Fig11_FineGray_Forest.png"
    if len(res_plot) == 0:
        if os.path.exists(fig11_path):
            os.remove(fig11_path)
        print("  Fig11 SKIPPED — no rows with valid CIs.")
    else:
        res_plot = res_plot.sort_values("sHR")
        fig, ax = plt.subplots(figsize=(11, max(9, len(res_plot) * 0.32)), facecolor=BG)
        y = np.arange(len(res_plot))
        ax.errorbar(res_plot["sHR"], y,
                    xerr=[res_plot["sHR"] - res_plot["sHR_CI_lo"],
                          res_plot["sHR_CI_hi"] - res_plot["sHR"]],
                    fmt="o", color=C5, ms=5, capsize=3, linewidth=1.2, ecolor=C5)
        ax.axvline(1, color="red", ls="--", lw=1.3, alpha=0.7)
        _log_hr_axis(ax)
        ax.set_yticks(y); ax.set_yticklabels([pretty(v) for v in res_plot["Variable"]], fontsize=8)
        ax.set_xlabel("Subdistribution Hazard Ratio (95% CI, cluster-robust)", fontsize=10)
        ax.set_title("Fine-Gray Model — Cancer-Specific Death\n"
                     "(competing risk = death from other causes)",
                     fontweight="bold", color=MALE)
        ax.grid(axis="x", alpha=0.3)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
        plt.tight_layout()
        plt.savefig(fig11_path, dpi=180, bbox_inches="tight")
        plt.close()
        print("  Fig11 saved")


# =============================================================================
# SECTION 16 — INTERACTION ANALYSES (Sex×Race, Sex×Income, Sex×Stage)
#              Likelihood-ratio test of main-effects model vs +interaction
# =============================================================================
print("=" * 70)
print("SECTION 16 — Interaction Analyses")
print("=" * 70)

def lrt_interaction(df, covariates, interaction_pair, event_col="css_death",
                     time_col="time"):
    """
    Unpenalized likelihood-ratio test, main-effects Cox vs the same model
    + all product terms for interaction_pair, using the explicit reference
    levels. Returns chi2, df, p and the interaction coefficients (log-HR and
    HR) so the model specification can be reported in full.
    """
    v1, v2 = interaction_pair
    covs = list(dict.fromkeys(covariates + [v1, v2]))
    d0 = df[[time_col, event_col] + covs].dropna()
    X = encode(d0, covs)
    X = X.loc[:, X.std() > 0]
    enc = pd.concat([d0[[time_col, event_col]], X], axis=1)

    cph_main = CoxPHFitter().fit(enc, duration_col=time_col, event_col=event_col)
    v1_cols = [c for c in X.columns if c == v1 or c.startswith(v1 + "_")]
    v2_cols = [c for c in X.columns if c == v2 or c.startswith(v2 + "_")]
    enc_int = enc.copy()
    inter_names = []
    for a_ in v1_cols:
        for b_ in v2_cols:
            name = f"{a_}__x__{b_}"
            if (enc_int[a_] * enc_int[b_]).std() > 0:
                enc_int[name] = enc_int[a_] * enc_int[b_]
                inter_names.append(name)
    cph_int = CoxPHFitter().fit(enc_int, duration_col=time_col, event_col=event_col)

    chi2_stat = 2 * (cph_int.log_likelihood_ - cph_main.log_likelihood_)
    df_diff = len(inter_names)
    p_lrt = stats.chi2.sf(chi2_stat, df_diff)
    s_ = cph_int.summary.loc[inter_names]
    inter_hr = pd.DataFrame({"Variable": inter_names, "log_HR": s_["coef"].values,
                             "SE": s_["se(coef)"].values, "HR": s_["exp(coef)"].values,
                             "CI_lo": s_["exp(coef) lower 95%"].values,
                             "CI_hi": s_["exp(coef) upper 95%"].values, "p": s_["p"].values})
    return {"pair": f"{v1} x {v2}", "chi2": chi2_stat, "df": df_diff, "p_LRT": p_lrt,
            "n": len(enc), "interaction_terms": inter_hr, "model": cph_int,
            "enc": enc_int}


if LIFELINES:
    interaction_pairs = [("Sex", "race_eth"), ("Sex", "income"), ("Sex", "stage"),
                         ("Sex", "era"), ("Sex", "under35"),   # sex x age (<35)
                         ("income", "era")]                    # area income over time
    INTERACTION_RESULTS = {}
    lrt_summary_rows = []
    all_inter_terms = []

    for pair in interaction_pairs:
        result = lrt_interaction(df_clean, COX_COVARIATES + ["Sex"], pair)
        INTERACTION_RESULTS[pair] = result
        p_str = "p<0.001" if result["p_LRT"] < 0.001 else f"p={result['p_LRT']:.3f}"
        print(f"  {result['pair']:20s}  LRT chi2={result['chi2']:.2f}  "
              f"df={result['df']}  {p_str}  (n={result['n']:,})")
        lrt_summary_rows.append({
            "Interaction": result["pair"], "chi2": round(result["chi2"], 2),
            "df": result["df"], "p_LRT": result["p_LRT"], "n": result["n"]
        })
        t = result["interaction_terms"].copy()
        t.insert(0, "Interaction", result["pair"])
        all_inter_terms.append(t)

    lrt_summary_df = pd.DataFrame(lrt_summary_rows)
    lrt_summary_df["p_LRT_FDR_BH"] = multipletests(
        lrt_summary_df["p_LRT"], method="fdr_bh"
    )[1]
    lrt_summary_df["p_LRT_Holm"] = multipletests(
        lrt_summary_df["p_LRT"], method="holm"
    )[1]
    lrt_summary_df["significant_FDR_0.05"] = lrt_summary_df["p_LRT_FDR_BH"] < 0.05
    lrt_summary_df.to_csv(f"{OUTDIR}/Table_Interaction_LRT_Summary.csv", index=False)
    pd.concat(all_inter_terms, ignore_index=True).to_csv(
        f"{OUTDIR}/Table_Interaction_Terms.csv", index=False)
    print("  Interaction tables saved with BH-FDR and Holm adjusted p-values")
    print("  NOTE: report Sex-stratified HRs (already in Fig6/Table_Cox_Male/Female.csv) "
          "for any interaction with p_LRT < 0.05 — the pooled main-effect HR is not "
          "interpretable on its own once an interaction is significant.")


# =============================================================================
# SECTION 17 — INVERSE PROBABILITY OF TREATMENT WEIGHTING (IPTW)
#              Complements the 1:1 PSM in Section 9 (Fig7) — IPTW uses the
#              whole cohort (no matching discard) and lets us report a
#              population-average treatment effect (ATE) alongside the
#              matched-pairs (ATT-like) estimate from PSM.
# =============================================================================
print("=" * 70)
print("SECTION 17 — IPTW (Sex as the exposure, mirrors PSM in Fig7)")
print("=" * 70)

def compute_iptw(df, treat_col, covariates, trim_pct=1.0):
    """
    Stabilized IPTW weights for a binary treat_col ('Yes'/'No'-coded).
    Trims weights below the trim_pct and above (100-trim_pct) percentile,
    a standard safeguard against extreme weights from near-positivity
    violations.
    """
    dfc = df.copy().dropna(subset=covariates + [treat_col])
    y = (dfc[treat_col] == "Yes").astype(int)
    ps = propensity(dfc, treat_col, covariates).clip(1e-4, 1 - 1e-4)
    p_treat = y.mean()

    sw = np.where(y == 1, p_treat / ps, (1 - p_treat) / (1 - ps))
    lo, hi = np.percentile(sw, [trim_pct, 100 - trim_pct])
    sw_trimmed = np.clip(sw, lo, hi)

    dfc = dfc.copy()
    dfc["_ps"] = ps
    dfc["_iptw"] = sw_trimmed
    return dfc


def smd(df, weight_col, treat_col, covariates):
    """Weighted standardized mean difference for each covariate (numeric or
    one-hot categorical), pre- and post-weighting. |SMD| < 0.1 ~ good balance."""
    X = encode(df, covariates)
    treated = (df[treat_col] == "Yes").values
    w = df[weight_col].values
    rows = []
    for col in X.columns:
        x = X[col].values.astype(float)
        # unweighted (raw) SMD
        m1, m0 = x[treated].mean(), x[~treated].mean()
        s = np.sqrt((x[treated].var() + x[~treated].var()) / 2)
        smd_raw = (m1 - m0) / s if s > 0 else 0.0
        # weighted SMD
        w1, w0 = w[treated], w[~treated]
        m1w = np.average(x[treated], weights=w1)
        m0w = np.average(x[~treated], weights=w0)
        v1w = np.average((x[treated] - m1w) ** 2, weights=w1)
        v0w = np.average((x[~treated] - m0w) ** 2, weights=w0)
        sw_ = np.sqrt((v1w + v0w) / 2)
        smd_w = (m1w - m0w) / sw_ if sw_ > 0 else 0.0
        rows.append({"Covariate": col, "SMD_unweighted": smd_raw, "SMD_IPTW": smd_w})
    return pd.DataFrame(rows)


if LIFELINES:
    df_clean["sex_bin"] = (df_clean["Sex"] == "Male").map({True: "Yes", False: "No"})
    df_iptw = compute_iptw(df_clean, "sex_bin", PSM_COVARIATES, trim_pct=1.0)
    print(f"  IPTW weights: median={np.median(df_iptw['_iptw']):.2f}  "
          f"range=[{df_iptw['_iptw'].min():.2f}, {df_iptw['_iptw'].max():.2f}] "
          f"(1st/99th pctile trimmed)")

    bal = smd(df_iptw, "_iptw", "sex_bin", PSM_COVARIATES)
    bal.to_csv(f"{OUTDIR}/Table_IPTW_Balance_SMD.csv", index=False)
    n_unbalanced_before = (bal["SMD_unweighted"].abs() > 0.1).sum()
    n_unbalanced_after = (bal["SMD_IPTW"].abs() > 0.1).sum()
    print(f"  Covariates with |SMD|>0.1 — before: {n_unbalanced_before}/{len(bal)}   "
          f"after IPTW: {n_unbalanced_after}/{len(bal)}")

    # Weighted KM (CSS/OS/NCSS) by sex under IPTW
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)
    outcomes_iptw = [
        ("css_death", "CSS — IPTW-weighted"),
        ("os_event", "OS — IPTW-weighted"),
        ("other_death", "NCSS — IPTW-weighted"),
    ]
    kmf = KaplanMeierFitter()
    for ax, (evt, ttl) in zip(axes, outcomes_iptw):
        for sex, col in [("No", FEMALE), ("Yes", MALE)]:
            m = df_iptw["sex_bin"] == sex
            kmf.fit(df_iptw.loc[m, "time"] / 12, df_iptw.loc[m, evt],
                    weights=df_iptw.loc[m, "_iptw"],
                    label=("Female" if sex == "No" else "Male"))
            kmf.plot_survival_function(ax=ax, color=col, ci_show=True, ci_alpha=0.12, linewidth=2)
        ax.set_title(ttl, fontweight="bold", fontsize=11, color=MALE)
        ax.set_xlabel("Time (years)"); ax.set_ylabel("Survival Probability")
        ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.25)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    fig.suptitle("EO-CRC — IPTW-Weighted Survival (Male vs Female, whole cohort)\n"
                 "Population-average estimate; complements the 1:1-matched PSM in Fig7",
                 fontsize=13, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig12_IPTW_Survival.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("  Fig12 saved")

    # Primary IPTW estimate = marginal (sex-only) weighted Cox with robust
    # sandwich SE (ATE). Secondary = weighted model also adjusted for covariates.
    iptw_rows = []
    for lab, covs in [("IPTW_marginal_robust", ["sex_bin"]),
                      ("IPTW_adjusted_robust", ["sex_bin"] + PSM_COVARIATES)]:
        cph_iptw, _ = fit_cox(df_iptw, covs, weights_col="_iptw")
        if cph_iptw:
            r = hr_table(cph_iptw).assign(model=lab)
            iptw_rows.append(r)
            sr = r[r["Variable"].str.contains("sex_bin")]
            print(f"  {lab}: HR male = {sr['HR'].iloc[0]:.3f} "
                  f"[{sr['CI_lo'].iloc[0]:.3f}\u2013{sr['CI_hi'].iloc[0]:.3f}] p={sr['p'].iloc[0]:.2g}")
    iptw_res = pd.concat(iptw_rows, ignore_index=True)
    iptw_res.to_csv(f"{OUTDIR}/Table_IPTW_Cox.csv", index=False)
    print("  Table_IPTW_Cox.csv saved")


# =============================================================================
# SECTION 18 — SENSITIVITY ANALYSES
#   (a) Exclude unknown-stage cases from the full adjusted Cox model
#   (b) "One primary only" vs "First primary" cohort definition
# =============================================================================
print("=" * 70)
print("SECTION 18 — Sensitivity Analyses")
print("=" * 70)

# ── (a) Known-stage-only sensitivity analysis ────────────────────────────────
df_known_stage = df_clean[df_clean["stage"] != "Unknown"].copy()
print(f"  (a) Known-stage-only cohort: n={len(df_known_stage):,} "
      f"(excluded {len(df_clean) - len(df_known_stage):,} unknown-stage cases, "
      f"{100*(1 - len(df_known_stage)/len(df_clean)):.1f}%)")

if LIFELINES:
    cph_known, _ = fit_cox(df_known_stage, COX_COVARIATES + ["Sex"])
    if cph_known:
        known_res = hr_table(cph_known)
        known_res.to_csv(f"{OUTDIR}/Table_Sensitivity_KnownStageOnly.csv", index=False)
        # quick comparison of the key HRs vs the main model (Section 12)
        if 'full_res' in dir():
            cmp_cols = ["Variable", "HR", "CI_lo", "CI_hi", "p"]
            merged = full_res[cmp_cols].merge(
                known_res[cmp_cols], on="Variable", suffixes=("_full", "_knownStageOnly"))
            merged.to_csv(f"{OUTDIR}/Table_Sensitivity_StageExclusion_Compare.csv", index=False)
            max_hr_shift = (merged["HR_full"] - merged["HR_knownStageOnly"]).abs().max()
            print(f"      Largest |HR shift| vs full model: {max_hr_shift:.3f} "
                  f"(C-stat known-stage-only: {cph_known.concordance_index_:.3f} "
                  f"vs full: {cph_full.concordance_index_:.3f})" if 'cph_full' in dir()
                  else f"      Largest |HR shift| vs full model: {max_hr_shift:.3f}")
        print("      Table_Sensitivity_KnownStageOnly.csv saved")

# ── (b) "One primary only" vs "First primary" cohort sensitivity ────────────
# SEER exports this as a "Sequence number" field (labels vary by SEER*Stat
# version, commonly "Sequence number" or "Sequence Number Central") with
# categories like "One primary only", "1st of 2 or more primaries", etc.
#
# Compares the full cohort restricted to "One primary only" with the
# "first primary" definition (one primary only + 1st of 2 or more primaries).
SEQ_COL_CANDIDATES = [c for c in df.columns if "equence" in c.lower()]
if SEQ_COL_CANDIDATES:
    SEQ_COL = SEQ_COL_CANDIDATES[0]
    print(f"  (b) Using sequence-number column: '{SEQ_COL}'")
    seq_vals = df_clean[SEQ_COL].astype(str)

    cohort_one_primary  = df_clean[seq_vals.str.contains("One primary only", case=False, na=False)]
    cohort_first_primary = df_clean[
        seq_vals.str.contains("One primary only", case=False, na=False) |
        seq_vals.str.contains("1st of 2 or more primaries", case=False, na=False)
    ]
    print(f"      'One primary only' cohort:  n={len(cohort_one_primary):,}")
    print(f"      'First primary' cohort:     n={len(cohort_first_primary):,} "
          f"(adds {len(cohort_first_primary) - len(cohort_one_primary):,} patients whose "
          f"EO-CRC was their first of multiple primaries)")

    if LIFELINES:
        seq_results = {}
        for label, sub in [("OnePrimaryOnly", cohort_one_primary),
                            ("FirstPrimary", cohort_first_primary)]:
            cph_seq, _ = fit_cox(sub, COX_COVARIATES + ["Sex"])
            if cph_seq:
                seq_results[label] = hr_table(cph_seq)
                seq_results[label].to_csv(f"{OUTDIR}/Table_Sensitivity_{label}.csv", index=False)
                print(f"      {label}: C-stat={cph_seq.concordance_index_:.3f}  "
                      f"Table_Sensitivity_{label}.csv saved")
        if len(seq_results) == 2:
            merged_seq = seq_results["OnePrimaryOnly"][["Variable", "HR", "CI_lo", "CI_hi", "p"]].merge(
                seq_results["FirstPrimary"][["Variable", "HR", "CI_lo", "CI_hi", "p"]],
                on="Variable", suffixes=("_onePrimary", "_firstPrimary")
            )
            merged_seq.to_csv(f"{OUTDIR}/Table_Sensitivity_PrimarySeq_Compare.csv", index=False)
            print("      Table_Sensitivity_PrimarySeq_Compare.csv saved")
else:
    print("  (b) SKIPPED — no 'Sequence number' column in the input file. "
          "Re-export from SEER*Stat with the 'Sequence number' / 'Sequence Number "
          "Central' field included, then re-run this section (see SEQ_COL_CANDIDATES "
          "logic above).")


# =============================================================================
# SECTION 19 — JOINPOINT-STYLE SEGMENTED REGRESSION (incidence trend APCs)
#
#  This is a BIC-selected piecewise log-linear regression, approximating the
#  logic of the NCI Joinpoint Regression Program (log(count) regressed on
#  year with 0-2 estimated breakpoints). It is NOT the official NCI Joinpoint
#  software (permutation-test model selection). The annual counts are
#  exported (Table_Joinpoint_Input_Counts*.csv) for analysis in NCI Joinpoint
#  (https://surveillance.cancer.gov/joinpoint/).
# =============================================================================
print("=" * 70)
print("SECTION 19 — Joinpoint-Style Incidence Trend Analysis")
print("=" * 70)

from itertools import combinations

def _fit_segmented(years, log_counts, joinpoints):
    X = [np.ones_like(years, dtype=float), years.astype(float)]
    for jp in joinpoints:
        X.append(np.clip(years - jp, 0, None))
    X = np.column_stack(X)
    beta, _, _, _ = np.linalg.lstsq(X, log_counts, rcond=None)
    rss = np.sum((log_counts - X @ beta) ** 2)
    return rss, beta, X.shape[1]

def _bic(rss, n, k):
    return n * np.log(max(rss, 1e-10) / n) + k * np.log(n)

def joinpoint_search(years, counts, max_joinpoints=2, min_seg_years=3):
    years = np.asarray(years); counts = np.asarray(counts, dtype=float)
    log_counts = np.log(np.clip(counts, 1, None))
    n = len(years)
    candidates = years[min_seg_years:-min_seg_years] if n > 2 * min_seg_years else np.array([])
    best = None
    for k in range(0, max_joinpoints + 1):
        combos = [()] if k == 0 else list(combinations(candidates, k))
        for combo in combos:
            if k > 1 and any(b - a < min_seg_years for a, b in zip(combo, combo[1:])):
                continue
            rss, beta, kk = _fit_segmented(years, log_counts, combo)
            b = _bic(rss, n, kk)
            if best is None or b < best[0]:
                best = (b, combo, beta)
    return best  # (bic, joinpoints, beta)

def joinpoint_apc_table(years, counts, label, max_joinpoints=2):
    b_bic, jps, beta = joinpoint_search(years, counts, max_joinpoints=max_joinpoints)
    bounds = [years.min()] + list(jps) + [years.max()]
    slope = beta[1]
    slopes = [slope]
    for i in range(len(jps)):
        slope = slope + beta[2 + i]
        slopes.append(slope)
    # 95% CIs for each APC from the OLS covariance of the segmented fit.
    # These are CONDITIONAL on the selected joinpoints (they ignore joinpoint
    # location uncertainty), so they are narrower than NCI Joinpoint's CIs.
    yrs = np.asarray(years); lc = np.log(np.clip(np.asarray(counts, float), 1, None))
    X = np.column_stack([np.ones_like(yrs, dtype=float), yrs.astype(float)] +
                        [np.clip(yrs - jp, 0, None) for jp in jps])
    resid = lc - X @ beta
    dof = max(len(yrs) - X.shape[1], 1)
    cov = (resid @ resid / dof) * np.linalg.pinv(X.T @ X)
    tcrit = stats.t.ppf(0.975, dof)
    rows = []
    for i in range(len(bounds) - 1):
        c = np.zeros(X.shape[1]); c[1] = 1; c[2:2 + i] = 1
        se = np.sqrt(c @ cov @ c)
        apc = (np.exp(slopes[i]) - 1) * 100
        rows.append({"Series": label, "Segment_start": int(bounds[i]),
                     "Segment_end": int(bounds[i + 1]), "APC_pct_per_year": round(apc, 2),
                     "APC_CI_lo": round((np.exp(slopes[i] - tcrit * se) - 1) * 100, 2),
                     "APC_CI_hi": round((np.exp(slopes[i] + tcrit * se) - 1) * 100, 2),
                     "CI_note": "conditional on joinpoints; confirm with NCI Joinpoint"})
    return pd.DataFrame(rows), jps, beta

if LIFELINES or True:
    yearly = df_clean.groupby("Year of diagnosis").size()
    yearly.to_csv(f"{OUTDIR}/Table_Joinpoint_Input_Counts.csv", header=["n"])

    yr_by_sex = df_clean.groupby(["Year of diagnosis", "Sex"]).size().unstack(fill_value=0)

    series_to_test = [("Overall", yearly)]
    for sex in ["Male", "Female"]:
        if sex in yr_by_sex.columns:
            series_to_test.append((sex, yr_by_sex[sex]))

    apc_tables = []
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    colors_jp = {"Overall": C5, "Male": MALE, "Female": FEMALE}
    for label, series in series_to_test:
        years = series.index.values.astype(int)
        counts = series.values
        apc_tab, jps, beta = joinpoint_apc_table(years, counts, label)
        apc_tables.append(apc_tab)
        print(f"  {label:10s} joinpoint(s): {list(jps) if len(jps) else 'none'}")
        print(apc_tab.to_string(index=False))

        ax.scatter(years, counts, s=18, alpha=0.5, color=colors_jp.get(label, "grey"))
        X = [np.ones_like(years, dtype=float), years.astype(float)]
        for jp in jps:
            X.append(np.clip(years - jp, 0, None))
        X = np.column_stack(X)
        fitted = np.exp(X @ beta)
        ax.plot(years, fitted, color=colors_jp.get(label, "grey"), lw=2.2, label=label)
        for jp in jps:
            ax.axvline(jp, color=colors_jp.get(label, "grey"), ls=":", alpha=0.4)

    ax.set_title("Joinpoint-Style Segmented Regression — EO-CRC Annual Case Counts (2000\u20132023)",
                 fontweight="bold", color=MALE)
    ax.set_xlabel("Year of Diagnosis"); ax.set_ylabel("Case Count")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/Fig13_Joinpoint_Trend.png", dpi=180, bbox_inches="tight")
    plt.close()

    pd.concat(apc_tables, ignore_index=True).to_csv(f"{OUTDIR}/Table_Joinpoint_APC.csv", index=False)
    # Sensitivity: exclude 2020 (pandemic-related under-diagnosis); NCI
    # recommends excluding 2020 from trend fitting for SEER data.
    apc_no2020 = []
    for label, series in series_to_test:
        s20 = series[series.index != 2020]
        t_, _, _ = joinpoint_apc_table(s20.index.values.astype(int), s20.values,
                                       f"{label} (excl. 2020)")
        apc_no2020.append(t_)
    pd.concat(apc_no2020, ignore_index=True).to_csv(
        f"{OUTDIR}/Table_Joinpoint_APC_excl2020.csv", index=False)
    # Counts by sex in long format for the NCI Joinpoint program
    yr_by_sex.stack().rename("n").reset_index().to_csv(
        f"{OUTDIR}/Table_Joinpoint_Input_Counts_bySex.csv", index=False)
    print("  Table_Joinpoint_APC_excl2020.csv + by-sex input counts saved")
    print("  Fig13 + Table_Joinpoint_APC.csv saved")
    print("  Reminder: verify the reported APCs against the official NCI Joinpoint "
          "Regression Program before citing them in the manuscript.")


# =============================================================================
# SECTION 22 — ADDITIONAL ANALYSES: sequential adjustment, absolute effects,
#   E-values, 5-year-horizon era comparison, subgroup power, sensitivity
#   analyses, sex-specific baseline table, COVID-19 period
# =============================================================================
print("=" * 70)
print("SECTION 22 — Additional analyses")
print("=" * 70)

def _sex_hr(cph, label, extra=None):
    """Pull the male-vs-female row from a fitted model."""
    r = hr_table(cph)
    r = r[r["Variable"].isin(["Sex_Male", "sex_bin_Yes"])].iloc[0]
    out = {"Model": label, "HR_male": r["HR"], "CI_lo": r["CI_lo"],
           "CI_hi": r["CI_hi"], "p": r["p"]}
    out.update(extra or {})
    return out

if LIFELINES:
    # ── 22a. Sequential adjustment: crude -> minimal -> clinical -> SES
    #   Stage, treatment and marital status may lie on the pathway from sex to
    #   survival; the minimal model (sex, age, era) is the total-association
    #   estimand, the fuller models are "controlled" estimands. Report all.
    SEQ_MODELS = [
        ("M0 crude (sex only)", ["Sex"]),
        ("M1 minimal (sex + age + era)", ["Sex", "age_num", "era"]),
        ("M2 + race/ethnicity", ["Sex", "age_num", "era", "race_eth"]),
        ("M3 + tumour (stage, grade, site)",
         ["Sex", "age_num", "era", "race_eth", "stage", "grade", "cvr"]),
        ("M4 + treatment (surgery, chemo, radiation)",
         ["Sex", "age_num", "era", "race_eth", "stage", "grade", "cvr",
          "surgery", "chemo", "radiation"]),
        ("M5 full (+ marital status, county income)", COX_COVARIATES + ["Sex"]),
    ]
    seq_rows = []
    for lab, covs in SEQ_MODELS:
        m, enc_ = fit_cox(df_clean, covs)
        if m:
            seq_rows.append(_sex_hr(m, lab, {"n": len(enc_), "events": int(enc_["css_death"].sum()),
                                             "C_index": m.concordance_index_, "AIC": m.AIC_partial_}))
    seq_df = pd.DataFrame(seq_rows)
    seq_df.to_csv(f"{OUTDIR}/Table_Sequential_Models_SexHR.csv", index=False)
    print("\n  22a Sequential models — male vs female CSS HR:")
    print(seq_df.round(4).to_string(index=False))

    # ── 22b. Absolute effects: 5-yr CSS and RMST(60 mo) by sex, 95% CI
    from lifelines.utils import restricted_mean_survival_time

    def km_at(d, t):
        """KM survival at t with Greenwood SE."""
        k = KaplanMeierFitter().fit(d["time"], d["css_death"])
        et = k.event_table.loc[k.event_table.index <= t]
        S = float(k.predict(t))
        den = et["at_risk"] * (et["at_risk"] - et["observed"])
        g = (et["observed"][den > 0] / den[den > 0]).sum()
        return S, S * np.sqrt(g), k

    abs_rows = {}
    for sx in ["Male", "Female"]:
        d = df_clean[df_clean["Sex"] == sx]
        S5, se5, k = km_at(d, 60)
        # RMST to 60 months with its Greenwood-type standard error
        # (lifelines' return_variance gives the variance of min(T, 60) itself,
        # not of the estimator, so it is not used here).
        rm = restricted_mean_survival_time(k, t=60)
        et = k.event_table.loc[(k.event_table.index <= 60) & (k.event_table["observed"] > 0)]
        sf = k.survival_function_.iloc[:, 0]
        def _area_from(t0):
            s_ = sf[(sf.index >= t0) & (sf.index <= 60)]
            tt = np.append(s_.index.values, 60.0)
            return float(np.sum(s_.values * np.diff(tt)))
        den = et["at_risk"] * (et["at_risk"] - et["observed"])
        ok = den > 0
        rv = float(np.sum([_area_from(t) ** 2 * dd / dn for t, dd, dn in
                           zip(et.index[ok], et["observed"][ok], den[ok])]))
        abs_rows[sx] = (S5, se5, rm, np.sqrt(rv))
    (Sm, sem, Rm, rsm), (Sf, sef, Rf, rsf) = abs_rows["Male"], abs_rows["Female"]
    d5, se_d5 = Sf - Sm, np.sqrt(sem**2 + sef**2)
    dR, se_dR = Rf - Rm, np.sqrt(rsm**2 + rsf**2)
    abs_df = pd.DataFrame([
        {"Measure": "5-yr CSS, female", "Estimate": Sf, "CI_lo": Sf - 1.96*sef, "CI_hi": Sf + 1.96*sef},
        {"Measure": "5-yr CSS, male", "Estimate": Sm, "CI_lo": Sm - 1.96*sem, "CI_hi": Sm + 1.96*sem},
        {"Measure": "5-yr CSS difference (F - M), percentage points",
         "Estimate": d5*100, "CI_lo": (d5 - 1.96*se_d5)*100, "CI_hi": (d5 + 1.96*se_d5)*100},
        {"Measure": "RMST to 60 mo, female (months)", "Estimate": Rf, "CI_lo": Rf - 1.96*rsf, "CI_hi": Rf + 1.96*rsf},
        {"Measure": "RMST to 60 mo, male (months)", "Estimate": Rm, "CI_lo": Rm - 1.96*rsm, "CI_hi": Rm + 1.96*rsm},
        {"Measure": "RMST difference (F - M), months",
         "Estimate": dR, "CI_lo": dR - 1.96*se_dR, "CI_hi": dR + 1.96*se_dR},
    ])
    abs_df.to_csv(f"{OUTDIR}/Table_Absolute_Effects_RMST.csv", index=False)
    print("\n  22b Absolute effects (unadjusted KM):")
    print(abs_df.round(3).to_string(index=False))

    # ── 22b2. 5-year KM survival by sex for CSS, OS and non-cancer survival,
    #    and 5-year CSS by stage and sex (95% CI, Greenwood)
    def _km5(d, evt):
        k = KaplanMeierFitter().fit(d["time"], d[evt])
        ci = k.confidence_interval_survival_function_
        S = float(k.predict(60))
        j = ci.index[ci.index <= 60].max()
        return S, float(ci.loc[j].iloc[0]), float(ci.loc[j].iloc[1])
    rows5 = []
    for sx in ["Female", "Male"]:
        d = df_clean[df_clean["Sex"] == sx]
        for evt, lab in [("css_death", "CSS"), ("os_event", "OS"), ("other_death", "NCSS")]:
            S, lo, hi = _km5(d, evt)
            rows5.append({"Group": "All stages", "Sex": sx, "Endpoint": lab,
                          "Surv_5yr": S, "CI_lo": lo, "CI_hi": hi, "n": len(d)})
        for stg in ["Localized", "Regional", "Distant", "Unknown"]:
            ds = d[d["stage"] == stg]
            S, lo, hi = _km5(ds, "css_death")
            rows5.append({"Group": stg, "Sex": sx, "Endpoint": "CSS",
                          "Surv_5yr": S, "CI_lo": lo, "CI_hi": hi, "n": len(ds)})
    surv5 = pd.DataFrame(rows5)
    surv5.to_csv(f"{OUTDIR}/Table_5yr_Survival_bySex_Stage.csv", index=False)
    print("\n  22b2 5-year KM survival by sex / stage:")
    print(surv5.round(3).to_string(index=False))

    # ── 22c. E-value for the full-model sex HR
    #   Outcome is common (~32% CSS deaths), so convert HR to approximate RR
    #   with VanderWeele's formula RR = (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR)),
    #   then E = RR + sqrt(RR(RR - 1)). E-value for the CI uses the limit
    #   closest to 1 (E = 1 if the CI crosses 1).
    def _hr_to_rr_common(hr):
        return (1 - 0.5 ** np.sqrt(hr)) / (1 - 0.5 ** np.sqrt(1 / hr))
    def _evalue(rr):
        rr = rr if rr >= 1 else 1 / rr
        return rr + np.sqrt(rr * (rr - 1))
    full_sex = seq_df[seq_df["Model"].str.startswith("M5")].iloc[0]
    ev_rows = []
    for lab, r_ in [("M1 minimal", seq_df.iloc[1]), ("M5 full", full_sex)]:
        e_pt = _evalue(_hr_to_rr_common(r_["HR_male"]))
        lim = r_["CI_lo"] if r_["HR_male"] >= 1 else r_["CI_hi"]
        e_ci = 1.0 if (r_["CI_lo"] <= 1 <= r_["CI_hi"]) else _evalue(_hr_to_rr_common(lim))
        ev_rows.append({"Model": lab, "HR": r_["HR_male"], "E_value_point": e_pt, "E_value_CI": e_ci})
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(f"{OUTDIR}/Table_Evalue.csv", index=False)
    print("\n  22c E-values (common-outcome HR->RR conversion):")
    print(ev_df.round(3).to_string(index=False))

    # ── 22d. Era comparison at a common 5-yr horizon
    d60 = df_clean.copy()
    d60["css_60"] = ((d60["css_death"] == 1) & (d60["time"] <= 60)).astype(int)
    d60["time_60"] = d60["time"].clip(upper=60)
    era_rows = []
    for era in ["2000–07", "2008–15", "2016–23"]:
        sub = d60[d60["era"] == era]
        row = {"Era": era, "n": len(sub), "events_by_60mo": int(sub["css_60"].sum())}
        for sx in ["Female", "Male"]:
            k = KaplanMeierFitter().fit(sub.loc[sub["Sex"] == sx, "time_60"],
                                        sub.loc[sub["Sex"] == sx, "css_60"])
            row[f"CSS_5yr_{sx}"] = float(k.predict(60))
        row["CSS_5yr_diff_F_minus_M_pp"] = (row["CSS_5yr_Female"] - row["CSS_5yr_Male"]) * 100
        for lab, covs in [("crude", ["Sex"]),
                          ("adjusted", [c for c in COX_COVARIATES if c != "era"] + ["Sex"])]:
            m, _ = fit_cox(sub, covs, event_col="css_60", time_col="time_60")
            if m:
                h = _sex_hr(m, lab)
                row.update({f"HR_{lab}": h["HR_male"], f"CI_lo_{lab}": h["CI_lo"],
                            f"CI_hi_{lab}": h["CI_hi"], f"p_{lab}": h["p"]})
        era_rows.append(row)
    era60 = pd.DataFrame(era_rows)
    era60.to_csv(f"{OUTDIR}/Table_Era_5yrHorizon.csv", index=False)
    r60 = lrt_interaction(d60, COX_COVARIATES + ["Sex"], ("Sex", "era"),
                          event_col="css_60", time_col="time_60")
    print("\n  22d Era comparison censored at 60 months:")
    print(era60.round(3).to_string(index=False))
    print(f"      Sex x era LRT (60-mo horizon, adjusted): chi2={r60['chi2']:.2f}, "
          f"df={r60['df']}, p={r60['p_LRT']:.3g}")
    r60["interaction_terms"].to_csv(f"{OUTDIR}/Table_SexEra_Interaction_60mo.csv", index=False)

    # Era-specific ADJUSTED male HRs implied by the full-follow-up interaction
    # model: exp(b_male + b_male:era). This explains why the LRT can be
    # significant while the crude era-specific HRs (Table_Era_HR) look similar.
    if ("Sex", "era") in INTERACTION_RESULTS:
        im = INTERACTION_RESULTS[("Sex", "era")]["model"]
        b, V = im.params_, im.variance_matrix_
        rows_ = []
        for era, term in [("2000–07", None), ("2008–15", "Sex_Male__x__era_2008–15"),
                          ("2016–23", "Sex_Male__x__era_2016–23")]:
            c = pd.Series(0.0, index=b.index); c["Sex_Male"] = 1
            if term in b.index: c[term] = 1
            est, se = float(c @ b), float(np.sqrt(c @ V.values @ c))
            rows_.append({"Era": era, "HR_male_adjusted": np.exp(est),
                          "CI_lo": np.exp(est - 1.96*se), "CI_hi": np.exp(est + 1.96*se)})
        pd.DataFrame(rows_).to_csv(f"{OUTDIR}/Table_Era_HR_fromInteractionModel.csv", index=False)
        print("      Era-specific adjusted HRs from interaction model saved")

    # ── 22e. Under-35 subgroup: size, events, power
    y35 = df_clean[df_clean["age_num"] <= 34]
    D = int(y35["css_death"].sum()); pm = (y35["Sex"] == "Male").mean()
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    hr_mdd = np.exp(z / np.sqrt(D * pm * (1 - pm)))
    u35 = {"n_under35": len(y35), "events_under35": D, "pct_male": pm * 100,
           "min_detectable_HR_80pct_power": hr_mdd}
    if ("Sex", "under35") in INTERACTION_RESULTS:
        u35["sex_x_under35_LRT_p"] = INTERACTION_RESULTS[("Sex", "under35")]["p_LRT"]
    pd.DataFrame([u35]).to_csv(f"{OUTDIR}/Table_Under35_Power.csv", index=False)
    print(f"\n  22e Under-35: n={len(y35):,}, events={D:,}; minimum detectable HR "
          f"(80% power, alpha 0.05) = {hr_mdd:.3f}; "
          f"sex x <35 interaction p = {u35.get('sex_x_under35_LRT_p', float('nan')):.3g}")

    # ── 22e2. Sex HR within each stage (sex x stage interaction is tested in
    #    Section 16; if significant, stage-specific HRs are the interpretable
    #    quantity) and within each county-income group.
    strat_rows = []
    for var, levels in [("stage", ["Localized", "Regional", "Distant", "Unknown"]),
                        ("income", ["<$65k", "$65–84k", "$85–99k", "≥$100k"])]:
        for lev in levels:
            sub = df_clean[df_clean[var].astype(str) == lev]
            covs = [c for c in COX_COVARIATES if c != var] + ["Sex"]
            m, enc_ = fit_cox(sub, covs)
            if m:
                strat_rows.append(_sex_hr(m, f"{var} = {lev}",
                                          {"n": len(enc_), "events": int(enc_["css_death"].sum())}))
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(f"{OUTDIR}/Table_SexHR_byStage_byIncome.csv", index=False)
    print("\n  22e2 Adjusted male-vs-female HR within stage / income strata:")
    print(strat_df.round(3).to_string(index=False))

    # ── 22e3. Figure: adjusted male-vs-female HR by diagnosis era and by stage
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")
        ax = axes[0]
        eraA = pd.read_csv(f"{OUTDIR}/Table_Era_HR_fromInteractionModel.csv")
        eraB = pd.read_csv(f"{OUTDIR}/Table_Era_5yrHorizon.csv")
        y0 = np.arange(len(eraA))[::-1]
        ax.errorbar(eraA["HR_male_adjusted"], y0 + 0.12,
                    xerr=[eraA["HR_male_adjusted"] - eraA["CI_lo"], eraA["CI_hi"] - eraA["HR_male_adjusted"]],
                    fmt="o", color=MALE, capsize=3, label="Adjusted, full follow-up (interaction model)")
        ax.errorbar(eraB["HR_adjusted"], y0 - 0.12,
                    xerr=[eraB["HR_adjusted"] - eraB["CI_lo_adjusted"], eraB["CI_hi_adjusted"] - eraB["HR_adjusted"]],
                    fmt="s", color=C4, capsize=3, label="Adjusted, follow-up truncated at 5 years")
        ax.axvline(1, color="grey", ls="--", lw=1)
        ax.set_yticks(y0); ax.set_yticklabels(eraA["Era"])
        _log_hr_axis(ax); ax.set_xlim(0.9, 1.3)
        ax.set_xticks([0.9, 1.0, 1.1, 1.2, 1.3])
        ax.set_xlabel("Hazard ratio, male vs female (95% CI)")
        ax.set_title("A. By diagnosis era", loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
        ax = axes[1]
        st = strat_df[strat_df["Model"].str.startswith("stage")].reset_index(drop=True)
        y1 = np.arange(len(st))[::-1]
        ax.errorbar(st["HR_male"], y1, xerr=[st["HR_male"] - st["CI_lo"], st["CI_hi"] - st["HR_male"]],
                    fmt="o", color=MALE, capsize=3)
        ax.axvline(1, color="grey", ls="--", lw=1)
        ax.set_yticks(y1)
        ax.set_yticklabels([f"{m.split('= ')[1]} (n={n:,})" for m, n in zip(st["Model"], st["n"])])
        _log_hr_axis(ax); ax.set_xlim(0.9, 1.6)
        ax.set_xticks([0.9, 1.0, 1.2, 1.4, 1.6])
        ax.set_xlabel("Adjusted hazard ratio, male vs female (95% CI)")
        ax.set_title("B. By stage at diagnosis", loc="left", fontweight="bold")
        for a in axes:
            for sp in ["top", "right"]: a.spines[sp].set_visible(False)
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/Fig14_SexHR_byEra_byStage.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("  Fig14_SexHR_byEra_byStage.png saved")
    except Exception as e:
        print(f"  Fig14 skipped: {e}")

    # ── 22f. Age modelled categorically
    cov_agecat = ["age_cat"] + [c for c in COX_COVARIATES if c != "age_num"] + ["Sex"]
    m_lin, _ = fit_cox(df_clean, COX_COVARIATES + ["Sex"])
    m_cat, _ = fit_cox(df_clean, cov_agecat)
    if m_lin and m_cat:
        t_ = hr_table(m_cat)
        t_.to_csv(f"{OUTDIR}/Table_Sensitivity_AgeCategorical.csv", index=False)
        print(f"\n  22f AIC linear age = {m_lin.AIC_partial_:.1f}; categorical age = "
              f"{m_cat.AIC_partial_:.1f}")
        print(t_[t_["Variable"].str.startswith(("age_cat", "Sex"))].round(3).to_string(index=False))

    # ── 22g. Zero-survival-time cases included
    dz = df_with_zero.copy()
    n0 = int((dz["time"] == 0).sum())
    dz.loc[dz["time"] == 0, "time"] = 0.5
    mz = None
    if n0 == 0:
        print("\n  22g No zero-survival-time cases in the input (excluded at extraction) "
              "— sensitivity analysis not applicable.")
        if os.path.exists(f"{OUTDIR}/Table_Sensitivity_ZeroTime.csv"):
            os.remove(f"{OUTDIR}/Table_Sensitivity_ZeroTime.csv")
    else:
        mz, _ = fit_cox(dz, COX_COVARIATES + ["Sex"])
    if mz:
        zrow = _sex_hr(mz, "Full model incl. survival=0 (set to 0.5 mo)", {"n_zero_added": n0})
        pd.DataFrame([zrow]).to_csv(f"{OUTDIR}/Table_Sensitivity_ZeroTime.csv", index=False)
        print(f"\n  22g Including {n0:,} zero-time cases: HR male = {zrow['HR_male']:.3f} "
              f"[{zrow['CI_lo']:.3f}–{zrow['CI_hi']:.3f}]")

    # ── 22h. Insurance status, 2007+
    ins_col = [c for c in df_clean.columns if "insurance" in c.lower()]
    if ins_col:
        def ins_cat(x):
            s_ = str(x).lower()
            if "unknown" in s_: return "Unknown"
            if "uninsured" in s_: return "Uninsured"
            if "medicaid" in s_: return "Medicaid"
            if "insured" in s_: return "Insured"
            return "Unknown"
        d07 = df_clean[df_clean["Year of diagnosis"] >= 2007].copy()
        d07["insurance"] = d07[ins_col[0]].apply(ins_cat)
        print(f"\n  22h Insurance column '{ins_col[0]}', 2007+: {d07['insurance'].value_counts().to_dict()}")
        ins_rows = []
        for lab, covs in [("2007+ full model", COX_COVARIATES + ["Sex"]),
                          ("2007+ full model + insurance", COX_COVARIATES + ["Sex", "insurance"])]:
            m, _ = fit_cox(d07, covs)
            if m: ins_rows.append(_sex_hr(m, lab))
        pd.DataFrame(ins_rows).to_csv(f"{OUTDIR}/Table_Sensitivity_Insurance2007.csv", index=False)
        print(pd.DataFrame(ins_rows).round(3).to_string(index=False))
    else:
        print("\n  22h No insurance column in export — add 'Insurance Recode (2007+)' "
              "in SEER*Stat to run this sensitivity analysis.")

    # ── 22i. Table 1b: all characteristics by sex with SMD
    t1_vars = [("age_group", ["15–29", "30–39", "40–49"]),
               ("under35", ["<35", "35–49"]),
               ("race_eth", ["NH White", "NH Black", "Hispanic", "Asian/PI", "Other"]),
               ("married", ["Married", "Single/Other", "Unknown"]),
               ("income", ["<$65k", "$65–84k", "$85–99k", "≥$100k", "Unknown"]),
               ("rurality", ["Metro", "NonMetro", "Unknown"]),
               ("stage", ["Localized", "Regional", "Distant", "Unknown"]),
               ("grade", ["Grade I", "Grade II", "Grade III", "Grade IV", "Unknown"]),
               ("cvr", ["Colon", "Rectum/Rectosigmoid"]),
               ("surgery", ["Yes", "No", "Unknown"]),
               ("chemo", ["Yes", "No/Unknown"]),
               ("radiation", ["Yes", "No"]),
               ("era", ["2000–07", "2008–15", "2016–23"])]
    M_, F_ = df_clean[df_clean["Sex"] == "Male"], df_clean[df_clean["Sex"] == "Female"]
    t1b = []
    for v, cats in t1_vars:
        for c in cats:
            pm_, pf_ = (M_[v].astype(str) == c).mean(), (F_[v].astype(str) == c).mean()
            sd = np.sqrt((pm_*(1-pm_) + pf_*(1-pf_)) / 2)
            t1b.append({"Variable": v, "Category": c,
                        "Male_n": int((M_[v].astype(str) == c).sum()), "Male_pct": round(pm_*100, 1),
                        "Female_n": int((F_[v].astype(str) == c).sum()), "Female_pct": round(pf_*100, 1),
                        "SMD": round((pm_ - pf_) / sd, 3) if sd > 0 else 0.0})
    pd.DataFrame(t1b).to_csv(f"{OUTDIR}/Table1b_BySex_SMD.csv", index=False)
    print(f"\n  22i Table1b_BySex_SMD.csv saved ({len(t1b)} rows)")

# ── 22j. COVID-19: observed vs expected 2020–2023 counts and the
#    distant-stage share. If these do not support a "pandemic-era detection
#    deficit", remove objective 5 and that conclusion from the manuscript.
import statsmodels.api as sm
yc = df_clean.groupby("Year of diagnosis").size()
base = yc.loc[2015:2019]
glm = sm.GLM(base.values, sm.add_constant(base.index.values.astype(float)),
             family=sm.families.Poisson()).fit(scale="X2")
cov_rows = []
for yr in [2020, 2021, 2022, 2023]:
    if yr in yc.index:
        pr = glm.get_prediction(np.array([[1.0, float(yr)]])).summary_frame(alpha=0.05)
        exp_ = float(pr["mean"].iloc[0])
        # 95% prediction interval: Var = Var(mu_hat) + phi * mu (overdispersed Poisson)
        se_log = (np.log(float(pr["mean_ci_upper"].iloc[0])) - np.log(float(pr["mean_ci_lower"].iloc[0]))) / (2 * 1.96)
        sd_pred = np.sqrt((exp_ * se_log) ** 2 + glm.scale * exp_)
        cov_rows.append({"Year": yr, "Observed": int(yc[yr]), "Expected_from_2015_19_trend": round(exp_, 1),
                         "PI_lo": round(exp_ - 1.96 * sd_pred), "PI_hi": round(exp_ + 1.96 * sd_pred),
                         "Exp_CI_lo": round(float(pr["mean_ci_lower"].iloc[0]), 1),
                         "Exp_CI_hi": round(float(pr["mean_ci_upper"].iloc[0]), 1),
                         "Obs_minus_Exp_pct": round((yc[yr] - exp_) / exp_ * 100, 1)})
pd.DataFrame(cov_rows).to_csv(f"{OUTDIR}/Table_COVID_ObsVsExp.csv", index=False)
print("\n  22j COVID observed vs expected (Poisson trend 2015–2019, overdispersion-scaled):")
print(pd.DataFrame(cov_rows).to_string(index=False))

ks = df_clean[(df_clean["stage"] != "Unknown") & (df_clean["Year of diagnosis"] >= 2015)].copy()
ks["distant"] = (ks["stage"] == "Distant").astype(int)
dist_by_year = ks.groupby("Year of diagnosis")["distant"].agg(["mean", "size"])
dist_by_year.to_csv(f"{OUTDIR}/Table_COVID_DistantShare_byYear.csv")
ks["post2020"] = (ks["Year of diagnosis"] >= 2020).astype(int)
ks2 = ks[ks["Year of diagnosis"] >= 2017]
lg = sm.Logit(ks2["distant"], sm.add_constant(ks2[["post2020"]])).fit(disp=0)
or_, ci_ = np.exp(lg.params["post2020"]), np.exp(lg.conf_int().loc["post2020"])
print(f"      Distant-stage share 2020–23 vs 2017–19 (known stage): OR={or_:.3f} "
      f"[{ci_[0]:.3f}–{ci_[1]:.3f}], p={lg.pvalues['post2020']:.3g}")
pd.DataFrame([{"Comparison": "2020–23 vs 2017–19", "OR_distant": or_, "CI_lo": ci_[0],
               "CI_hi": ci_[1], "p": lg.pvalues["post2020"]}]).to_csv(
    f"{OUTDIR}/Table_COVID_DistantStage_OR.csv", index=False)


# =============================================================================
# SECTION 20 — RUN SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print(f"  Cohort n={len(df_clean):,}; CSS deaths {df_clean['css_death'].sum():,} "
      f"({df_clean['css_death'].mean()*100:.1f}%); median follow-up (reverse KM) "
      f"{MEDIAN_FU:.0f} months; stage unknown {(df_clean['stage']=='Unknown').mean()*100:.1f}%")
print(f"  All outputs in {OUTDIR}/ ; software versions in {OUTDIR}/session_info.txt")


# =============================================================================
# SECTION 21 — MANUSCRIPT PACKAGING (Main vs Supplementary)
#
#  Consolidates the 13 analysis figures + 20 analysis tables above into a
#  journal-ready set: 4 main figures, 3 main tables, 5 supplementary
#  figures, 7 supplementary tables. Figures that show the same comparison
#  under different methods (e.g. PSM-survival vs IPTW-survival, or
#  sex-stratified Cox vs Fine-Gray) are combined into single side-by-side
#  panels rather than kept as separate files. Nothing analytic is deleted —
#  every one of the 13 figures and 16 of the 20 tables is still present,
#  just consolidated. 4 tables that were purely intermediate/redundant are
#  dropped (see the printed list at the end of this section).
#
#  Swap MAIN_FIG4_CHOICE below to "ultra_young" if you'd rather lead the
#  main text with the <35 subgroup finding instead of the sex×era one.
# =============================================================================
print("=" * 70)
print("SECTION 21 — Manuscript Packaging (Main vs Supplementary)")
print("=" * 70)

import shutil
import matplotlib.image as mpimg

MAIN_FIG4_CHOICE = "sex_era"   # or "ultra_young"

MAIN_FIG_DIR = f"{OUTDIR}/Main_Figures"
MAIN_TAB_DIR = f"{OUTDIR}/Main_Tables"
SUPP_FIG_DIR = f"{OUTDIR}/Supplementary_Figures"
SUPP_TAB_DIR = f"{OUTDIR}/Supplementary_Tables"
for d in [MAIN_FIG_DIR, MAIN_TAB_DIR, SUPP_FIG_DIR, SUPP_TAB_DIR]:
    os.makedirs(d, exist_ok=True)


def _panel_grid(paths_labels, outfile, ncols, figsize, suptitle=None):
    """Compose already-rendered PNGs into one multi-panel figure with
    A/B/C labels. This is an image-composition merge of independently
    generated panels (not a re-fit joint plot) — quick and robust, at the
    cost of each sub-panel keeping its own original font sizes. Any panel
    whose source file doesn't exist is omitted rather than raising."""
    available = [(p, l) for p, l in paths_labels if os.path.exists(p)]
    if not available:
        print(f"    SKIPPED {outfile} — none of its source panels exist.")
        return
    n = len(available)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor=BG)
    axes = np.atleast_1d(axes).flatten()
    for ax, (path, label) in zip(axes, available):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(label, fontweight="bold", fontsize=13, loc="left", color=MALE)
    for ax in axes[n:]:
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight="bold", color=MALE)
    plt.tight_layout()
    plt.savefig(outfile, dpi=180, bbox_inches="tight")
    plt.close()


# ── MAIN FIGURES (4) ─────────────────────────────────────────────────────────
# Main Fig 1: incidence trend + COVID disruption + joinpoint segments
_panel_grid(
    [(f"{OUTDIR}/Fig1_Annual_Trend.png", "A"),
     (f"{OUTDIR}/Fig9_COVID_Era.png", "B"),
     (f"{OUTDIR}/Fig13_Joinpoint_Trend.png", "C")],
    f"{MAIN_FIG_DIR}/Figure1_IncidenceTrends.png",
    ncols=1, figsize=(11, 16),
    suptitle="Annual EO-CRC Case Counts, 2000\u20132023"
)

# Main Fig 2: KM survival by sex (single panel figure, just relocated)
shutil.copy(f"{OUTDIR}/Fig2_Survival_Sex.png", f"{MAIN_FIG_DIR}/Figure2_Survival_by_Sex.png")

# Main Fig 3: fully adjusted Cox forest plot (single panel, relocated)
shutil.copy(f"{OUTDIR}/Fig10_Forest_Full.png", f"{MAIN_FIG_DIR}/Figure3_AdjustedCoxForest.png")

# Main Fig 4: headline novel comparison (sex x era, or ultra-young if chosen above)
if MAIN_FIG4_CHOICE == "sex_era":
    shutil.copy(f"{OUTDIR}/Fig4_Sex_Era_Interaction.png", f"{MAIN_FIG_DIR}/Figure4_Sex_Era_Interaction.png")
    _leftover_fig = f"{OUTDIR}/Fig5_UltraYoung_Subgroup.png"
    _leftover_name = "SupplementaryFigure_S5_UltraYoung_Subgroup.png"
else:
    shutil.copy(f"{OUTDIR}/Fig5_UltraYoung_Subgroup.png", f"{MAIN_FIG_DIR}/Figure4_UltraYoung_Subgroup.png")
    _leftover_fig = f"{OUTDIR}/Fig4_Sex_Era_Interaction.png"
    _leftover_name = "SupplementaryFigure_S5_Sex_Era_Interaction.png"

if os.path.exists(f"{OUTDIR}/Fig14_SexHR_byEra_byStage.png"):
    shutil.copy(f"{OUTDIR}/Fig14_SexHR_byEra_byStage.png",
                f"{MAIN_FIG_DIR}/Figure5_SexHR_byEra_byStage.png")

# ── SUPPLEMENTARY FIGURES (5) ────────────────────────────────────────────────
shutil.copy(f"{OUTDIR}/Fig3_Stage_Age_Survival.png",
            f"{SUPP_FIG_DIR}/SupplementaryFigure_S1_Stage_Age_Survival.png")

_panel_grid(
    [(f"{OUTDIR}/Fig7_PSM_Sex_Survival.png", "A. Propensity-score matched"),
     (f"{OUTDIR}/Fig12_IPTW_Survival.png", "B. IPTW-weighted")],
    f"{SUPP_FIG_DIR}/SupplementaryFigure_S2_Sex_Survival_AdjustmentMethods.png",
    ncols=1, figsize=(12, 12),
    suptitle="Supplementary Figure S2. Sex Survival Difference Across Adjustment Methods"
)

_panel_grid(
    [(f"{OUTDIR}/Fig6_SexStratified_Forest.png", "A. Sex-stratified Cox"),
     (f"{OUTDIR}/Fig11_FineGray_Forest.png", "B. Fine-Gray subdistribution")],
    f"{SUPP_FIG_DIR}/SupplementaryFigure_S3_HR_Robustness_ModelType.png",
    ncols=2, figsize=(18, 10),
    suptitle="Supplementary Figure S3. Adjusted Hazard Ratios Across Model Types"
)

shutil.copy(f"{OUTDIR}/Fig8_Chemo_Stage_Stratified.png",
            f"{SUPP_FIG_DIR}/SupplementaryFigure_S4_Chemo_Stage_Stratified.png")
shutil.copy(_leftover_fig, f"{SUPP_FIG_DIR}/{_leftover_name}")

print(f"  Main figures  -> {MAIN_FIG_DIR}/")
print(f"  Supp figures  -> {SUPP_FIG_DIR}/")


# ── MAIN TABLES (3) ──────────────────────────────────────────────────────────
shutil.copy(f"{OUTDIR}/Table1_Baseline.csv", f"{MAIN_TAB_DIR}/Table1_Baseline.csv")

male_cox = pd.read_csv(f"{OUTDIR}/Table_Cox_Male.csv")
female_cox = pd.read_csv(f"{OUTDIR}/Table_Cox_Female.csv")
table2 = male_cox.merge(female_cox, on="Variable", how="outer", suffixes=("_Male", "_Female"))
table2 = table2[["Variable", "HR_Male", "CI_lo_Male", "CI_hi_Male", "p_Male",
                  "HR_Female", "CI_lo_Female", "CI_hi_Female", "p_Female"]]
table2.to_csv(f"{MAIN_TAB_DIR}/Table2_SexStratified_Cox.csv", index=False)

shutil.copy(f"{OUTDIR}/Table_Cox_Full.csv", f"{MAIN_TAB_DIR}/Table3_AdjustedCoxFull.csv")
print(f"  Main tables (3)   -> {MAIN_TAB_DIR}/")


# ── SUPPLEMENTARY TABLES (7) ─────────────────────────────────────────────────
with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS1_Era_HR.xlsx") as xl:
    pd.read_csv(f"{OUTDIR}/Table_Era_HR.csv").to_excel(xl, sheet_name="Crude_full_followup", index=False)
    for nm, sh in [("Table_Era_HR_fromInteractionModel.csv", "Adjusted_interaction_model"),
                   ("Table_Era_5yrHorizon.csv", "Censored_at_60mo")]:
        if os.path.exists(f"{OUTDIR}/{nm}"):
            pd.read_csv(f"{OUTDIR}/{nm}").to_excel(xl, sheet_name=sh, index=False)
shutil.copy(f"{OUTDIR}/Table_Cox_Under35.csv", f"{SUPP_TAB_DIR}/TableS2_Cox_Under35.csv")

# S3: interaction LRT summary + per-term detail, as two sheets of one file
with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS3_Interaction_Analyses.xlsx") as xl:
    pd.read_csv(f"{OUTDIR}/Table_Interaction_LRT_Summary.csv").to_excel(
        xl, sheet_name="LRT_Summary", index=False)
    pd.read_csv(f"{OUTDIR}/Table_Interaction_Terms.csv").to_excel(
        xl, sheet_name="Interaction_Terms", index=False)

# S4: sex-effect HR compared across every adjustment method used in the paper
# (full adjusted Cox, PSM, IPTW, Fine-Gray subdistribution), as one crisp
# one-row-per-method table, plus the full Fine-Gray-vs-cause-specific
# covariate table as a second sheet for readers who want every covariate.
def _sex_row(csv_path, hr_col, lo_col, hi_col, p_col, label):
    if not os.path.exists(csv_path):
        return None
    t = pd.read_csv(csv_path)
    if "Model" in t.columns and "Variable" not in t.columns:   # sequential table
        r = t[t["Model"].str.startswith("M1")]
    else:
        r = t[t["Variable"].str.contains("sex", case=False, na=False)]
    if r.empty:
        return None
    r = r.iloc[0]
    return {"Method": label, "HR": r[hr_col], "CI_lo": r[lo_col],
            "CI_hi": r[hi_col], "p": r[p_col]}

sex_effect_rows = []
for csv_path, hr_col, lo_col, hi_col, p_col, label in [
    (f"{OUTDIR}/Table_Cox_Full.csv", "HR", "CI_lo", "CI_hi", "p", "Full adjusted Cox"),
    (f"{OUTDIR}/Table_Sequential_Models_SexHR.csv", "HR_male", "CI_lo", "CI_hi", "p", "Minimal (sex+age+era) Cox"),
    (f"{OUTDIR}/Table_Cox_PSM_Sex.csv", "HR", "CI_lo", "CI_hi", "p", "1:1 PSM"),
    (f"{OUTDIR}/Table_IPTW_Cox.csv", "HR", "CI_lo", "CI_hi", "p", "IPTW"),
    (f"{OUTDIR}/Table_FineGray_CSS.csv", "sHR", "sHR_CI_lo", "sHR_CI_hi", "p_robust", "Fine-Gray (subdistribution)"),
]:
    row = _sex_row(csv_path, hr_col, lo_col, hi_col, p_col, label)
    if row:
        sex_effect_rows.append(row)

with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS4_SexEffect_AcrossMethods.xlsx") as xl:
    pd.DataFrame(sex_effect_rows).to_excel(xl, sheet_name="Sex_Effect_All_Methods", index=False)
    if os.path.exists(f"{OUTDIR}/Table_FineGray_vs_CauseSpecific.csv"):
        pd.read_csv(f"{OUTDIR}/Table_FineGray_vs_CauseSpecific.csv").to_excel(
            xl, sheet_name="FineGray_vs_CauseSpecific_All", index=False)

with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS5_Balance_SMD.xlsx") as xl:   # PSM + IPTW
    pd.read_csv(f"{OUTDIR}/Table_PSM_Balance_SMD.csv").to_excel(xl, sheet_name="PSM", index=False)
    pd.read_csv(f"{OUTDIR}/Table_IPTW_Balance_SMD.csv").to_excel(xl, sheet_name="IPTW", index=False)
    pd.read_csv(f"{OUTDIR}/Table_PSM_TargetPopulation.csv").to_excel(xl, sheet_name="PSM_target_population", index=False)

with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS6_Sensitivity_Analyses.xlsx") as xl:
    pd.read_csv(f"{OUTDIR}/Table_Sensitivity_StageExclusion_Compare.csv").to_excel(
        xl, sheet_name="StageExclusion", index=False)
    if os.path.exists(f"{OUTDIR}/Table_Sensitivity_PrimarySeq_Compare.csv"):
        pd.read_csv(f"{OUTDIR}/Table_Sensitivity_PrimarySeq_Compare.csv").to_excel(
            xl, sheet_name="PrimarySequence", index=False)
    for nm, sh in [("Table_Sensitivity_AgeCategorical.csv", "AgeCategorical"),
                   ("Table_Sensitivity_ZeroTime.csv", "ZeroSurvivalTime"),
                   ("Table_Sensitivity_Insurance2007.csv", "Insurance_2007plus")]:
        if os.path.exists(f"{OUTDIR}/{nm}"):
            pd.read_csv(f"{OUTDIR}/{nm}").to_excel(xl, sheet_name=sh, index=False)

with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS7_Joinpoint_APC.xlsx") as xl:
    pd.read_csv(f"{OUTDIR}/Table_Joinpoint_APC.csv").to_excel(xl, sheet_name="All_years", index=False)
    pd.read_csv(f"{OUTDIR}/Table_Joinpoint_APC_excl2020.csv").to_excel(xl, sheet_name="Excluding_2020", index=False)

# S8 — additional analyses
with pd.ExcelWriter(f"{SUPP_TAB_DIR}/TableS8_Revision_Analyses.xlsx") as xl:
    for nm, sh in [("Table_Sequential_Models_SexHR.csv", "Sequential_models"),
                   ("Table_Absolute_Effects_RMST.csv", "Absolute_effects_RMST"),
                   ("Table_5yr_Survival_bySex_Stage.csv", "Survival_5yr_by_sex_stage"),
                   ("Table_Evalue.csv", "E_values"),
                   ("Table_Under35_Power.csv", "Under35_power"),
                   ("Table_SexHR_byStage_byIncome.csv", "SexHR_by_stage_income"),
                   ("Table_COVID_ObsVsExp.csv", "COVID_obs_vs_exp"),
                   ("Table_COVID_DistantStage_OR.csv", "COVID_distant_stage"),
                   ("Table1b_BySex_SMD.csv", "Table1b_by_sex")]:
        if os.path.exists(f"{OUTDIR}/{nm}"):
            pd.read_csv(f"{OUTDIR}/{nm}").to_excel(xl, sheet_name=sh, index=False)

print(f"  Supp tables (7)   -> {SUPP_TAB_DIR}/")

print()
print("  DROPPED (not carried into either main or supplementary):")
print("    - Table_Joinpoint_Input_Counts.csv   (raw counts feeding Fig13, not a result)")
print("    - Table_Sensitivity_KnownStageOnly.csv (superseded by the *_Compare version)")
print("    - Table_Sensitivity_OnePrimaryOnly.csv (superseded by the *_Compare version)")
print("    - Table_Sensitivity_FirstPrimary.csv   (superseded by the *_Compare version)")
print()
print("  Final counts: 4 main figures, 3 main tables, "
      "5 supplementary figures, 8 supplementary tables.")
