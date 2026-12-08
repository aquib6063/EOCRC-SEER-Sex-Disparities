# Sex and Socioeconomic Disparities in Early-Onset Colorectal Cancer (SEER 17, 2000–2023): analysis code

`eocrc_analysis.py` reproduces every cohort count, table and figure in the manuscript and its supplementary material, starting from one SEER*Stat case listing.

## Data

The data come from the SEER 17 registries, as a case listing exported from SEER*Stat. Approved users can get SEER data from the National Cancer Institute (https://seer.cancer.gov/data/). The terms of the SEER data agreement do not allow the data to be redistributed, so the input file is not included here.

The export contains these SEER*Stat variables, and the script expects them under exactly these column names: Age recode with <1 year olds and 90+; Sex; Year of diagnosis; Race recode (W, B, AI, API); Origin recode NHIA (Hispanic, Non-Hisp); Marital status at diagnosis; Median household income inflation adj to 2024; Rural-Urban Continuum Code; Primary Site - labeled; Histologic Type ICD-O-3; Behavior recode for analysis; Grade Recode (thru 2017); Grade Clinical (2018+); Grade Pathological (2018+); Summary stage 2000 (1998-2017); Derived EOD 2018 T/N/M Recode (2018+); Radiation recode; Chemotherapy recode (yes, no/unk); RX Summ--Surg Prim Site (1998-2022); RX Summ--Surg Prim Site 2023 (2023+); Survival months; Survival months flag; SEER cause-specific death classification; SEER other cause of death classification; Vital status recode (study cutoff used); Sequence number.

## Requirements

- Python 3.9 or later, with the packages in `requirements.txt` (`pip install -r requirements.txt`)
- R 4.0 or later, with the `survival` package (used only for the Fine–Gray model)

## Run

```
python3 eocrc_analysis.py --input seereocrcupdated.csv --outdir outputs
```

Everything is written to `outputs/`:
- `Main_Figures/`, `Main_Tables/`, `Supplementary_Figures/` and `Supplementary_Tables/` hold the outputs as they appear in the manuscript.
- `Table_*.csv` and `Fig*.png` hold the individual analysis outputs.
- `Table_Cohort_Waterfall.csv` gives the cohort flow counts.
- `QC_Unknown_by_Year.csv` gives the share of unknown values for each derived variable, by diagnosis year.
- `session_info.txt` records the software versions and the random seed (42).

## Notes

- Stage is SEER summary stage (Localized, Regional or Distant). It comes from Summary Stage 2000 for cases diagnosed 2000–2017. For 2018–2023 it is derived from the Derived EOD 2018 T, N and M recodes using the Summary Stage 2018 rules: M1 is Distant; N1–N2 or T4 is Regional; T1–T3 with N0 and M0 is Localized.
- All Cox models are unpenalized. The reference level for each categorical variable is listed in the `REF` dictionary in the script.
- The joinpoint-style trend analysis in the script approximates NCI's method. Annual counts are exported so the trends can be fitted in NCI Joinpoint.
