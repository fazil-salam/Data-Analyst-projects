"""
=================================================================
Project  : Data Quality Pipeline — Automated Validation & Checks
File     : data_quality_pipeline.py
Author   : Abdul Fazil Abdul Salam
Date     : 2024-11-18
Version  : 1.0
Purpose  : Ingests a raw student data batch and runs 6 automated
           quality checks — null detection, range validation,
           duplicate removal, referential integrity, IQR outliers,
           and z-score outliers — flagging bad records before they
           reach downstream dashboards or ML models.
=================================================================

=================================================================
PROJECT 8: Data Quality Pipeline — Automated Validation & Checks
=================================================================

WHAT THIS PROJECT DOES:
  Replicates the IDP data quality workflow: ingesting raw pipeline
  data and running automated checks that flag bad records BEFORE
  they corrupt downstream dashboards or ML model inputs.

  Checks performed:
    1. Null / missing value check
    2. Data type validation
    3. Range validation (values within expected bounds)
    4. Duplicate record detection
    5. Referential integrity (foreign key check)
    6. Outlier detection (IQR + Z-score methods)
    7. Distribution drift alert (compares to baseline stats)

  Each failing record is flagged with the specific rule it broke.
  A final quality report is printed and exported.

CONCEPTS:
  IQR outlier     : value below Q1 - 1.5*IQR or above Q3 + 1.5*IQR
  Z-score outlier : value more than 3 standard deviations from mean
  Drift alert     : current batch mean deviates from baseline by >2 std
  Referential integrity: every foreign key must exist in the reference table

HOW TO RUN:
  pip install pandas numpy scipy
  python data_quality_pipeline.py

OUTPUT:
  quality_report.csv : record-level quality flags
  summary printed to console
=================================================================
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


# =================================================================
# STEP 1: GENERATE RAW PIPELINE DATA (with injected issues)
# =================================================================

def generate_raw_data(n=2000):
    """
    Generates a realistic raw student data batch with intentional
    quality issues injected — the kind that appear in real ETL pipelines.
    """
    valid_institutions = ['Univ_A', 'Univ_B', 'Univ_C', 'Univ_D']

    df = pd.DataFrame({
        'student_id':    range(1001, 1001 + n),
        'age':           np.random.randint(18, 40, n).astype(float),
        'english_score': np.random.normal(80, 10, n),
        'gpa':           np.random.uniform(2.0, 4.0, n),
        'app_score':     np.random.randint(40, 100, n).astype(float),
        'institution':   np.random.choice(valid_institutions, n),
        'region':        np.random.choice(['Ontario', 'Quebec', 'BC', 'Alberta'], n),
        'enrolled':      np.random.choice([0, 1], n, p=[0.65, 0.35]),
    })

    # ── Inject realistic data quality issues ─────────────────────
    idx = df.index.tolist()
    np.random.shuffle(idx)

    # 1. Missing values (~4%)
    df.loc[idx[:30], 'age'] = np.nan
    df.loc[idx[30:55], 'english_score'] = np.nan
    df.loc[idx[55:70], 'gpa'] = np.nan

    # 2. Out-of-range values
    df.loc[idx[70:85], 'age'] = -5          # negative age
    df.loc[idx[85:95], 'gpa'] = 9.5         # GPA > 4.0
    df.loc[idx[95:105], 'english_score'] = 200  # impossible score

    # 3. Duplicate records (~2%)
    dupe_idx = idx[105:145]
    df = pd.concat([df, df.loc[dupe_idx]], ignore_index=True)

    # 4. Invalid foreign keys (institution not in reference table)
    df.loc[df.index[-20:], 'institution'] = 'Univ_UNKNOWN'

    # 5. Extreme outliers in app_score
    outlier_idx = np.random.choice(df.index[:n], 15, replace=False)
    df.loc[outlier_idx, 'app_score'] = np.random.choice([5, 8, 99, 100], 15)

    print(f"Raw batch loaded: {len(df):,} records\n")
    return df, valid_institutions


# =================================================================
# STEP 2: RUN QUALITY CHECKS
# =================================================================

def check_nulls(df):
    """Flags records with any missing values in critical columns."""
    critical_cols = ['age', 'english_score', 'gpa', 'app_score']
    mask = df[critical_cols].isnull().any(axis=1)
    return mask, f"NULL in critical column ({critical_cols})"


def check_ranges(df):
    """Flags records where numeric values fall outside valid business rules."""
    mask = (
        (df['age'] < 15) | (df['age'] > 80) |
        (df['english_score'] < 0) | (df['english_score'] > 160) |
        (df['gpa'] < 0.0) | (df['gpa'] > 4.0) |
        (df['app_score'] < 0) | (df['app_score'] > 100)
    )
    return mask.fillna(False), "Out-of-range value"


def check_duplicates(df):
    """Flags duplicate student_id records (all occurrences after the first)."""
    mask = df.duplicated(subset=['student_id'], keep='first')
    return mask, "Duplicate student_id"


def check_referential_integrity(df, valid_institutions):
    """Flags records where institution is not in the reference master list."""
    mask = ~df['institution'].isin(valid_institutions)
    return mask, "Invalid institution (referential integrity)"


def check_outliers_iqr(df, column='app_score'):
    """
    IQR method: flags values more than 1.5 * IQR below Q1 or above Q3.
    More robust to extreme values than z-score.
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    mask = (df[column] < Q1 - 1.5 * IQR) | (df[column] > Q3 + 1.5 * IQR)
    return mask.fillna(False), f"IQR outlier in {column}"


def check_outliers_zscore(df, column='english_score', threshold=3.0):
    """
    Z-score method: flags values more than `threshold` std devs from mean.
    Sensitive to extreme values; use alongside IQR.
    """
    col = df[column].dropna()
    z_scores = np.abs(stats.zscore(col))
    outlier_idx = col.index[z_scores > threshold]
    mask = pd.Series(False, index=df.index)
    mask[outlier_idx] = True
    return mask, f"Z-score outlier in {column} (>{threshold}σ)"


def check_distribution_drift(df, column='english_score'):
    """
    Compares this batch's distribution to historical baseline stats.
    Flags the entire batch if the mean has drifted by more than 2 std devs.
    This simulates MLflow-style drift monitoring in a pipeline context.
    """
    # Simulated historical baseline (from past 6 months)
    baseline_mean = 80.0
    baseline_std  = 10.0

    current_mean = df[column].dropna().mean()
    drift_in_stds = abs(current_mean - baseline_mean) / baseline_std

    print(f"\n── Distribution Drift Check ({column}) ──")
    print(f"  Baseline mean  : {baseline_mean:.1f}")
    print(f"  Current mean   : {current_mean:.2f}")
    print(f"  Drift          : {drift_in_stds:.2f} standard deviations")

    if drift_in_stds > 2.0:
        print(f"  ⚠️  ALERT: significant drift detected! Investigate data source.")
    else:
        print(f"  ✓  Within acceptable range.")


# =================================================================
# STEP 3: RUN ALL CHECKS + AGGREGATE FLAGS
# =================================================================

def run_all_checks(df, valid_institutions):
    """Runs all checks and returns a DataFrame with per-record flags."""
    checks = [
        check_nulls(df),
        check_ranges(df),
        check_duplicates(df),
        check_referential_integrity(df, valid_institutions),
        check_outliers_iqr(df, 'app_score'),
        check_outliers_zscore(df, 'english_score'),
    ]

    df = df.copy()
    df['quality_flags'] = ''
    df['failed_checks'] = 0

    for mask, label in checks:
        df.loc[mask, 'quality_flags'] += label + '; '
        df.loc[mask, 'failed_checks'] += 1

    df['quality_flags'] = df['quality_flags'].str.rstrip('; ')
    df['is_clean'] = df['failed_checks'] == 0

    return df


# =================================================================
# STEP 4: REPORT
# =================================================================

def print_report(df, checks_run):
    """Prints a structured quality report to the console."""
    total = len(df)
    clean = df['is_clean'].sum()
    flagged = total - clean

    print("\n" + "=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    print(f"  Total records  : {total:,}")
    print(f"  Clean records  : {clean:,}  ({clean/total:.1%})")
    print(f"  Flagged records: {flagged:,}  ({flagged/total:.1%})")

    print(f"\n  Breakdown by check:")
    check_labels = [
        "Null values",
        "Out-of-range",
        "Duplicates",
        "Referential integrity",
        "IQR outliers (app_score)",
        "Z-score outliers (english_score)",
    ]
    for label, (mask, _) in zip(check_labels, checks_run):
        print(f"    {label:38s}: {mask.sum():4d} records")

    # Records failing multiple checks
    multi_fail = (df['failed_checks'] > 1).sum()
    print(f"\n  Records with 2+ issues  : {multi_fail}")

    # Quality score (100% = all records pass all checks)
    quality_score = clean / total * 100
    print(f"\n  PIPELINE QUALITY SCORE  : {quality_score:.1f}/100")
    if quality_score >= 90:
        print(f"  Status: ✓ PASS — acceptable quality, proceed to load")
    elif quality_score >= 75:
        print(f"  Status: ⚠ WARN — review flagged records before loading")
    else:
        print(f"  Status: ✗ FAIL — too many issues, halt pipeline and investigate")

    # Save report
    df.to_csv('quality_report.csv', index=False)
    print(f"\n  Saved: quality_report.csv")


# =================================================================
# MAIN
# =================================================================

def main():
    print("\n" + "=" * 60)
    print("DATA QUALITY PIPELINE — Automated Validation")
    print("=" * 60 + "\n")

    # Generate raw data with issues
    df, valid_institutions = generate_raw_data(n=2000)

    # Run individual checks (keep references for report)
    checks_run = [
        check_nulls(df),
        check_ranges(df),
        check_duplicates(df),
        check_referential_integrity(df, valid_institutions),
        check_outliers_iqr(df, 'app_score'),
        check_outliers_zscore(df, 'english_score'),
    ]

    # Distribution drift check
    check_distribution_drift(df, 'english_score')

    # Aggregate all flags
    df_flagged = run_all_checks(df, valid_institutions)

    # Print report
    print_report(df_flagged, checks_run)

    # Show a sample of flagged records
    print("\nSample of flagged records:")
    sample = df_flagged[~df_flagged['is_clean']][
        ['student_id', 'age', 'english_score', 'gpa', 'institution', 'quality_flags']
    ].head(8)
    print(sample.to_string(index=False))

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("  quality_report.csv : full record-level quality flags")
    print("  Review flagged records before loading to downstream systems.")


if __name__ == "__main__":
    main()
