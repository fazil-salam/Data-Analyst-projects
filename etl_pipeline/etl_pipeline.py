"""
=================================================================
Project  : Python ETL Pipeline — Multi-Source Data Consolidation
File     : etl_pipeline.py
Author   : Abdul Fazil Abdul Salam
Date     : 2024-11-18
Version  : 1.0
Purpose  : Simulates the IDP workflow of extracting student and
           application data from multiple CSV sources, transforming
           and cleaning it, then loading into a centralized SQLite
           reporting database with automated outlier flagging.
=================================================================

=================================================================
PROJECT 4: Python ETL Pipeline — Multi-Source Data Consolidation
=================================================================

WHAT THIS PROJECT DOES:
  Simulates the IDP workflow of pulling student/application data
  from multiple source files, transforming and cleaning it, then
  loading it into a centralized SQLite reporting database.

  ETL = Extract → Transform → Load

  EXTRACT : Read 3 raw CSV files (students, applications, institutions)
  TRANSFORM: Join tables, clean nulls, fix types, flag outliers
  LOAD     : Write clean data to SQLite + summary CSV report

HOW TO RUN:
  pip install pandas numpy
  python etl_pipeline.py

OUTPUT:
  data/raw/                : 3 raw source CSVs (auto-generated)
  data/clean/report.csv    : cleaned consolidated dataset
  data/reporting.db        : SQLite database with final table
=================================================================
"""

import os
import sqlite3
import numpy as np
import pandas as pd

np.random.seed(42)

# =================================================================
# STEP 1: GENERATE RAW SOURCE DATA
# =================================================================
# In a real pipeline you'd read from APIs, databases, or file drops.
# Here we generate synthetic data that mimics 3 IDP source systems.

def generate_raw_data():
    """Creates 3 synthetic raw CSV files representing different source systems."""

    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/clean', exist_ok=True)

    n = 2000  # number of student records

    # ── Source 1: Student CRM System ────────────────────────────
    students = pd.DataFrame({
        'student_id': range(1001, 1001 + n),
        'name': [f"Student_{i}" for i in range(n)],
        'age': np.random.randint(17, 35, n),
        'region': np.random.choice(['Ontario', 'Quebec', 'BC', 'Alberta', 'International'], n),
        'english_score': np.random.randint(50, 120, n),      # IELTS-like score
        'gpa': np.round(np.random.uniform(2.0, 4.0, n), 2),
    })
    # Inject realistic data quality issues
    students.loc[students.sample(frac=0.04).index, 'age'] = np.nan        # 4% missing age
    students.loc[students.sample(frac=0.03).index, 'english_score'] = -1  # invalid scores
    students.loc[students.sample(frac=0.02).index, 'gpa'] = 9.9           # out-of-range GPA
    students.to_csv('data/raw/students.csv', index=False)

    # ── Source 2: Application Tracking System ───────────────────
    applications = pd.DataFrame({
        'app_id': range(5001, 5001 + n),
        'student_id': range(1001, 1001 + n),
        'program': np.random.choice(['MBA', 'MEngineering', 'MSc', 'MData', 'MFinance'], n),
        'institution': np.random.choice(['Univ_A', 'Univ_B', 'Univ_C', 'Univ_D'], n),
        'app_score': np.random.randint(40, 100, n),
        'status': np.random.choice(
            ['Enrolled', 'Rejected', 'Pending', 'Withdrawn'],
            n, p=[0.35, 0.40, 0.15, 0.10]
        ),
        'counsellor_id': np.random.randint(1, 20, n),
    })
    # Inject duplicates (common in real ETL sources)
    dupe_rows = applications.sample(frac=0.02)
    applications = pd.concat([applications, dupe_rows], ignore_index=True)
    applications.to_csv('data/raw/applications.csv', index=False)

    # ── Source 3: Institution Fee Registry ──────────────────────
    institutions = pd.DataFrame({
        'institution': ['Univ_A', 'Univ_B', 'Univ_C', 'Univ_D'],
        'country': ['Canada', 'Canada', 'USA', 'UK'],
        'avg_tuition_usd': [28000, 32000, 45000, 38000],
        'ranking': [85, 120, 60, 95],
    })
    institutions.to_csv('data/raw/institutions.csv', index=False)

    print("Generated raw source files:")
    print(f"  students.csv     : {len(students):,} rows")
    print(f"  applications.csv : {len(applications):,} rows (includes ~2% duplicates)")
    print(f"  institutions.csv : {len(institutions)} rows\n")

    return students, applications, institutions


# =================================================================
# STEP 2: EXTRACT
# =================================================================

def extract():
    """Reads all raw source CSVs into DataFrames."""
    print("=" * 55)
    print("STEP 2: EXTRACT — Reading source files")
    print("=" * 55)

    students = pd.read_csv('data/raw/students.csv')
    applications = pd.read_csv('data/raw/applications.csv')
    institutions = pd.read_csv('data/raw/institutions.csv')

    print(f"  students.csv     : {len(students):,} rows, {students.shape[1]} columns")
    print(f"  applications.csv : {len(applications):,} rows, {applications.shape[1]} columns")
    print(f"  institutions.csv : {len(institutions)} rows\n")

    return students, applications, institutions


# =================================================================
# STEP 3: TRANSFORM
# =================================================================

def transform(students, applications, institutions):
    """
    Cleans and consolidates the three source datasets.

    Steps:
      1. Remove duplicate application records
      2. Fix invalid values (negative scores, out-of-range GPA)
      3. Impute missing age with median
      4. Join all three tables on common keys
      5. Flag outlier records using IQR method
      6. Create derived features (conversion flag, risk tier)
    """
    print("=" * 55)
    print("STEP 3: TRANSFORM — Cleaning and joining")
    print("=" * 55)

    # ── 3a: Remove duplicates ────────────────────────────────────
    before = len(applications)
    applications = applications.drop_duplicates(subset=['app_id'])
    print(f"  Duplicates removed     : {before - len(applications)}")

    # ── 3b: Fix invalid values ───────────────────────────────────
    invalid_score = students['english_score'] < 0
    students.loc[invalid_score, 'english_score'] = np.nan
    print(f"  Invalid english scores : {invalid_score.sum()} → set to NaN")

    invalid_gpa = students['gpa'] > 4.0
    students.loc[invalid_gpa, 'gpa'] = np.nan
    print(f"  Invalid GPA values     : {invalid_gpa.sum()} → set to NaN")

    # ── 3c: Impute missing values ────────────────────────────────
    students['age'].fillna(students['age'].median(), inplace=True)
    students['english_score'].fillna(students['english_score'].median(), inplace=True)
    students['gpa'].fillna(students['gpa'].median(), inplace=True)
    print(f"  Missing values imputed with column medians")

    # ── 3d: Join tables ──────────────────────────────────────────
    df = applications.merge(students, on='student_id', how='left')
    df = df.merge(institutions, on='institution', how='left')
    print(f"  Joined dataset         : {len(df):,} rows, {df.shape[1]} columns")

    # ── 3e: Derived features ─────────────────────────────────────
    df['converted'] = (df['status'] == 'Enrolled').astype(int)

    # Risk tier: based on GPA and english score
    conditions = [
        (df['gpa'] >= 3.5) & (df['english_score'] >= 90),
        (df['gpa'] >= 2.8) & (df['english_score'] >= 70),
    ]
    df['risk_tier'] = np.select(conditions, ['LOW', 'MEDIUM'], default='HIGH')

    # ── 3f: Flag outliers (IQR method on app_score) ──────────────
    Q1 = df['app_score'].quantile(0.25)
    Q3 = df['app_score'].quantile(0.75)
    IQR = Q3 - Q1
    df['is_outlier'] = (
        (df['app_score'] < Q1 - 1.5 * IQR) |
        (df['app_score'] > Q3 + 1.5 * IQR)
    ).astype(int)
    print(f"  Outliers flagged       : {df['is_outlier'].sum()} records\n")

    return df


# =================================================================
# STEP 4: LOAD
# =================================================================

def load(df):
    """
    Saves the clean dataset to two destinations:
      1. CSV report for business analysts
      2. SQLite database for downstream dashboards / ML models
    """
    print("=" * 55)
    print("STEP 4: LOAD — Writing to destinations")
    print("=" * 55)

    # ── Destination 1: CSV report ────────────────────────────────
    report_path = 'data/clean/report.csv'
    df.to_csv(report_path, index=False)
    print(f"  Saved: {report_path}  ({len(df):,} rows)")

    # ── Destination 2: SQLite database ───────────────────────────
    db_path = 'data/reporting.db'
    conn = sqlite3.connect(db_path)
    df.to_sql('student_applications', conn, if_exists='replace', index=False)
    conn.close()
    print(f"  Saved: {db_path}  (table: student_applications)")


# =================================================================
# STEP 5: VALIDATION REPORT
# =================================================================

def validation_report(df):
    """Prints a summary of the final dataset quality."""
    print("\n" + "=" * 55)
    print("PIPELINE VALIDATION REPORT")
    print("=" * 55)
    print(f"Total records           : {len(df):,}")
    print(f"Null values remaining   : {df.isnull().sum().sum()}")
    print(f"Enrolled (converted)    : {df['converted'].sum():,} ({df['converted'].mean():.1%})")
    print(f"Risk tiers:")
    for tier, count in df['risk_tier'].value_counts().items():
        print(f"  {tier:8s}: {count:,} ({count/len(df):.1%})")
    print(f"Outliers flagged        : {df['is_outlier'].sum()}")
    print(f"\nConversion rate by region:")
    print(df.groupby('region')['converted'].mean().sort_values(ascending=False).to_string())


# =================================================================
# MAIN
# =================================================================

def main():
    print("\n" + "=" * 55)
    print("ETL PIPELINE — Student Application Data")
    print("=" * 55 + "\n")

    print("STEP 1: GENERATE raw source data...")
    generate_raw_data()

    students, applications, institutions = extract()
    df = transform(students, applications, institutions)
    load(df)
    validation_report(df)

    print("\n" + "=" * 55)
    print("ETL COMPLETE")
    print("=" * 55)
    print("  data/clean/report.csv  : clean consolidated dataset")
    print("  data/reporting.db      : SQLite database")


if __name__ == "__main__":
    main()
