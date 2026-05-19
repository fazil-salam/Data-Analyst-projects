"""
=================================================================
Project  : Statistical Analysis & Hypothesis Testing
File     : hypothesis_testing.py
Author   : Abdul Fazil Abdul Salam
Date     : 2024-11-18
Version  : 1.0
Purpose  : Answers 3 real business questions from student enrollment
           data using formal statistical tests — chi-squared for
           regional conversion differences, independent t-test for
           English score gaps, and Pearson correlation for GPA vs
           application score relationship.
=================================================================

=================================================================
PROJECT 5: Statistical Analysis & Hypothesis Testing
=================================================================

WHAT THIS PROJECT DOES:
  Answers 3 real business questions from enrollment data using
  formal statistical tests — the same type of analysis done
  at IDP Education on 500K+ student records.

  QUESTION 1: Do students from different regions convert at
              different rates? (Chi-squared test)

  QUESTION 2: Do enrolled students score higher on English tests
              than non-enrolled students? (Independent t-test)

  QUESTION 3: Is GPA correlated with application score?
              (Pearson correlation)

CONCEPTS:
  p-value   : probability the result is due to random chance
              p < 0.05 → statistically significant (real effect)
  t-test    : compares means of two groups
  chi-squared: tests if two categorical variables are independent
  correlation: measures linear relationship strength (-1 to +1)

HOW TO RUN:
  pip install pandas numpy scipy matplotlib seaborn
  python hypothesis_testing.py

OUTPUT:
  enrollment_analysis.png : charts for all 3 tests
=================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

np.random.seed(42)


# =================================================================
# GENERATE SYNTHETIC STUDENT DATA
# =================================================================

def generate_data(n=5000):
    """
    Generates synthetic student enrollment data.
    Regions have intentionally different conversion rates
    so the statistical tests can detect real effects.
    """
    regions = ['Ontario', 'Quebec', 'BC', 'Alberta', 'International']
    # Ontario and International have higher conversion rates
    region_conv = {'Ontario': 0.45, 'Quebec': 0.30, 'BC': 0.35,
                   'Alberta': 0.28, 'International': 0.50}

    records = []
    for _ in range(n):
        region = np.random.choice(regions)
        converted = np.random.binomial(1, region_conv[region])

        # Enrolled students tend to have higher English scores
        if converted:
            english = np.random.normal(loc=88, scale=8)
            gpa = np.random.normal(loc=3.4, scale=0.4)
        else:
            english = np.random.normal(loc=75, scale=10)
            gpa = np.random.normal(loc=3.0, scale=0.5)

        app_score = 0.4 * gpa * 25 + 0.3 * (english - 50) + np.random.normal(0, 5)
        app_score = np.clip(app_score, 40, 100)

        records.append({
            'region': region,
            'english_score': round(np.clip(english, 40, 120), 1),
            'gpa': round(np.clip(gpa, 2.0, 4.0), 2),
            'app_score': round(app_score, 1),
            'enrolled': converted,
        })

    df = pd.DataFrame(records)
    print(f"Dataset: {len(df):,} students")
    print(f"Overall conversion rate: {df['enrolled'].mean():.1%}\n")
    return df


# =================================================================
# TEST 1: CHI-SQUARED — Regional conversion differences
# =================================================================

def test1_chi_squared(df):
    """
    Tests whether region and enrollment status are independent.

    H0 (null hypothesis) : Region has NO effect on enrollment rate
    H1 (alternative)     : Region DOES affect enrollment rate

    If p < 0.05 → reject H0 → region matters for conversion strategy
    """
    print("=" * 60)
    print("TEST 1: Chi-Squared — Does region affect conversion?")
    print("=" * 60)

    # Build contingency table
    contingency = pd.crosstab(df['region'], df['enrolled'],
                               rownames=['Region'],
                               colnames=['Enrolled (0=No, 1=Yes)'])

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    print(f"\nContingency Table (counts):")
    print(contingency)
    print(f"\nConversion rate by region:")
    print(df.groupby('region')['enrolled'].mean().sort_values(ascending=False)
          .apply(lambda x: f"{x:.1%}").to_string())
    print(f"\nChi-squared statistic : {chi2:.4f}")
    print(f"Degrees of freedom    : {dof}")
    print(f"p-value               : {p_value:.6f}")

    if p_value < 0.05:
        print(f"\n→ SIGNIFICANT (p < 0.05): Region DOES affect enrollment rate.")
        print(f"  Business action: allocate counsellors by region conversion strength.")
    else:
        print(f"\n→ NOT SIGNIFICANT (p ≥ 0.05): No evidence region affects enrollment.")

    return chi2, p_value, contingency


# =================================================================
# TEST 2: INDEPENDENT T-TEST — English score vs enrollment
# =================================================================

def test2_ttest(df):
    """
    Tests whether enrolled students have significantly higher
    English scores than non-enrolled students.

    H0: Mean English score is the SAME for enrolled and non-enrolled
    H1: Enrolled students have HIGHER English scores

    One-tailed t-test (we expect the direction to be positive)
    """
    print("\n" + "=" * 60)
    print("TEST 2: T-Test — Do enrolled students score higher on English?")
    print("=" * 60)

    enrolled = df[df['enrolled'] == 1]['english_score']
    not_enrolled = df[df['enrolled'] == 0]['english_score']

    t_stat, p_two_tailed = stats.ttest_ind(enrolled, not_enrolled)
    p_one_tailed = p_two_tailed / 2   # one-tailed (we hypothesize direction)

    # Cohen's d — effect size (how large is the difference in practical terms?)
    pooled_std = np.sqrt((enrolled.std()**2 + not_enrolled.std()**2) / 2)
    cohens_d = (enrolled.mean() - not_enrolled.mean()) / pooled_std

    print(f"\n  Enrolled     — Mean: {enrolled.mean():.1f}  Std: {enrolled.std():.1f}  n={len(enrolled):,}")
    print(f"  Not Enrolled — Mean: {not_enrolled.mean():.1f}  Std: {not_enrolled.std():.1f}  n={len(not_enrolled):,}")
    print(f"\n  t-statistic  : {t_stat:.4f}")
    print(f"  p-value      : {p_one_tailed:.6f} (one-tailed)")
    print(f"  Cohen's d    : {cohens_d:.3f}  ({'small' if cohens_d < 0.3 else 'medium' if cohens_d < 0.7 else 'large'} effect)")

    if p_one_tailed < 0.05:
        print(f"\n→ SIGNIFICANT: Enrolled students score {enrolled.mean() - not_enrolled.mean():.1f} points")
        print(f"  higher on English tests — not due to chance.")
        print(f"  Business action: English score is a strong predictor — use in lead scoring model.")
    else:
        print(f"\n→ NOT SIGNIFICANT: No evidence of score difference.")

    return t_stat, p_one_tailed, enrolled, not_enrolled


# =================================================================
# TEST 3: PEARSON CORRELATION — GPA vs Application score
# =================================================================

def test3_correlation(df):
    """
    Measures the linear relationship between GPA and application score.

    r = +1.0 → perfect positive correlation
    r =  0.0 → no linear relationship
    r = -1.0 → perfect negative correlation

    p-value tests: is this correlation significantly different from 0?
    """
    print("\n" + "=" * 60)
    print("TEST 3: Pearson Correlation — GPA vs Application Score")
    print("=" * 60)

    r, p_value = stats.pearsonr(df['gpa'], df['app_score'])

    strength = (
        'very weak' if abs(r) < 0.2 else
        'weak' if abs(r) < 0.4 else
        'moderate' if abs(r) < 0.6 else
        'strong' if abs(r) < 0.8 else
        'very strong'
    )

    print(f"\n  Pearson r  : {r:.4f}  ({strength} positive correlation)")
    print(f"  p-value    : {p_value:.6f}")
    print(f"  r²         : {r**2:.4f}  (GPA explains {r**2:.1%} of variance in app score)")

    if p_value < 0.05:
        print(f"\n→ SIGNIFICANT: GPA and application score are correlated.")
        print(f"  Business action: both features should be used in the lead scoring model.")

    return r, p_value


# =================================================================
# PLOTS
# =================================================================

def plot_all(df, contingency, enrolled_scores, not_enrolled_scores, r):
    """Saves a 3-panel visualization of all test results."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Statistical Analysis — Student Enrollment Data', fontsize=14, fontweight='bold')

    # Plot 1: Conversion rate by region
    conv_rates = df.groupby('region')['enrolled'].mean().sort_values(ascending=False)
    axes[0].bar(conv_rates.index, conv_rates.values * 100, color='steelblue', edgecolor='white')
    axes[0].set_title('Conversion Rate by Region\n(Chi-Squared Test)', fontweight='bold')
    axes[0].set_ylabel('Conversion Rate (%)')
    axes[0].set_ylim(0, 70)
    axes[0].tick_params(axis='x', rotation=20)
    for i, v in enumerate(conv_rates.values):
        axes[0].text(i, v * 100 + 1, f"{v:.1%}", ha='center', fontsize=9)

    # Plot 2: English score distributions
    axes[1].hist(not_enrolled_scores, bins=30, alpha=0.6, color='#e74c3c',
                 label=f'Not Enrolled (μ={not_enrolled_scores.mean():.1f})')
    axes[1].hist(enrolled_scores, bins=30, alpha=0.6, color='#2ecc71',
                 label=f'Enrolled (μ={enrolled_scores.mean():.1f})')
    axes[1].set_title('English Score Distribution\n(Independent T-Test)', fontweight='bold')
    axes[1].set_xlabel('English Score')
    axes[1].set_ylabel('Count')
    axes[1].legend()

    # Plot 3: GPA vs App Score scatter
    sample = df.sample(500)
    colors = sample['enrolled'].map({1: '#2ecc71', 0: '#e74c3c'})
    axes[2].scatter(sample['gpa'], sample['app_score'], c=colors, alpha=0.4, s=15)
    m, b = np.polyfit(df['gpa'], df['app_score'], 1)
    x_line = np.linspace(df['gpa'].min(), df['gpa'].max(), 100)
    axes[2].plot(x_line, m * x_line + b, 'k--', linewidth=2, label=f'r = {r:.3f}')
    axes[2].set_title('GPA vs Application Score\n(Pearson Correlation)', fontweight='bold')
    axes[2].set_xlabel('GPA')
    axes[2].set_ylabel('Application Score')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('enrollment_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: enrollment_analysis.png")


# =================================================================
# MAIN
# =================================================================

def main():
    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS — Enrollment Data")
    print("=" * 60 + "\n")

    df = generate_data(n=5000)

    chi2, p_chi2, contingency    = test1_chi_squared(df)
    t_stat, p_t, enrolled, not_e = test2_ttest(df)
    r, p_r                       = test3_correlation(df)

    plot_all(df, contingency, enrolled, not_e, r)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Test 1 Chi-Squared : p={p_chi2:.4f}  → {'SIGNIFICANT ✓' if p_chi2 < 0.05 else 'not significant'}")
    print(f"  Test 2 T-Test      : p={p_t:.4f}  → {'SIGNIFICANT ✓' if p_t < 0.05 else 'not significant'}")
    print(f"  Test 3 Correlation : r={r:.4f}  → {'SIGNIFICANT ✓' if p_r < 0.05 else 'not significant'}")
    print("\nAll significant results should inform feature selection for lead scoring model.")


if __name__ == "__main__":
    main()
