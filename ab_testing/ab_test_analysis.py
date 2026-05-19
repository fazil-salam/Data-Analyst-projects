"""
=================================================================
Project  : A/B Testing — Marketing Campaign Analysis
File     : ab_test_analysis.py
Author   : Abdul Fazil Abdul Salam
Date     : 2024-11-18
Version  : 1.0
Purpose  : Simulates and analyzes an A/B test comparing two email
           marketing campaigns using a two-proportion z-test.
           Computes statistical significance, confidence intervals,
           Cohen's h effect size, and business impact estimate.
=================================================================

=================================================================
PROJECT 7: A/B Testing — Marketing Campaign Analysis
=================================================================

WHAT THIS PROJECT DOES:
  Simulates and analyzes an A/B test on two email marketing
  campaigns, exactly as done at IDP to compare campaign variants
  for student enrollment conversion.

  Campaign A (control)  : existing email template
  Campaign B (variant)  : new personalized email

  The test answers: "Is Campaign B's higher conversion rate
  genuinely better, or just random luck?"

CONCEPTS:
  A/B Test        : split audience into two groups, change ONE thing,
                    measure the outcome difference
  p-value         : probability the difference is due to random chance
                    (p < 0.05 = real difference, not luck)
  Confidence Interval: range where the true conversion rate likely falls
  Effect size     : how large is the practical difference? (Cohen's h)
  Statistical power: probability of detecting a real effect if it exists
  MDE             : Minimum Detectable Effect — smallest lift worth detecting

HOW TO RUN:
  pip install pandas numpy scipy matplotlib
  python ab_test_analysis.py

OUTPUT:
  ab_test_results.png : full visual report of the A/B test
=================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm

np.random.seed(42)


# =================================================================
# STEP 1: SIMULATE THE EXPERIMENT
# =================================================================

def simulate_ab_test(n_a=5000, n_b=5000, conv_a=0.32, conv_b=0.37):
    """
    Simulates sending Campaign A to n_a users and Campaign B to n_b users.

    Each user either converts (1) or doesn't (0).
    The binomial distribution models this coin-flip per user.

    conv_a: true conversion rate of Campaign A (32%)
    conv_b: true conversion rate of Campaign B (37%) — 5pp lift
    """
    results_a = np.random.binomial(1, conv_a, n_a)
    results_b = np.random.binomial(1, conv_b, n_b)

    df = pd.DataFrame({
        'user_id': range(1, n_a + n_b + 1),
        'campaign': ['A'] * n_a + ['B'] * n_b,
        'converted': list(results_a) + list(results_b),
    })

    print(f"Campaign A: {n_a:,} users | {results_a.sum():,} conversions | "
          f"rate = {results_a.mean():.2%}")
    print(f"Campaign B: {n_b:,} users | {results_b.sum():,} conversions | "
          f"rate = {results_b.mean():.2%}")
    print(f"Observed lift: {results_b.mean() - results_a.mean():.2%}\n")

    return df, results_a, results_b


# =================================================================
# STEP 2: TWO-PROPORTION Z-TEST
# =================================================================

def run_z_test(results_a, results_b):
    """
    Tests whether the conversion rate difference between A and B
    is statistically significant.

    H0: conv_B = conv_A  (no difference)
    H1: conv_B > conv_A  (B is better)

    Uses a one-tailed test because we predict B will be HIGHER.
    If we had no prediction of direction, we'd use two-tailed.
    """
    n_a, n_b = len(results_a), len(results_b)
    conv_a, conv_b = results_a.mean(), results_b.mean()

    # Pooled proportion (used under H0 where both rates are assumed equal)
    p_pool = (results_a.sum() + results_b.sum()) / (n_a + n_b)

    # Standard error of the difference
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))

    # Z-score: how many standard errors is the observed difference from 0?
    z_stat = (conv_b - conv_a) / se

    # One-tailed p-value (we test if B > A)
    p_value = 1 - norm.cdf(z_stat)

    print("=" * 60)
    print("Z-TEST RESULTS")
    print("=" * 60)
    print(f"  Z-statistic  : {z_stat:.4f}")
    print(f"  p-value      : {p_value:.6f}  (one-tailed)")
    print(f"  Significance : α = 0.05")
    print()

    if p_value < 0.05:
        print(f"  → SIGNIFICANT ✓ — Campaign B outperforms A.")
        print(f"  → Reject H0: the {conv_b - conv_a:.2%} lift is NOT due to random chance.")
        print(f"  → Recommendation: ROLL OUT Campaign B to full audience.")
    else:
        print(f"  → NOT SIGNIFICANT — Cannot conclude B is better than A.")
        print(f"  → Recommendation: Continue testing or investigate Campaign B further.")

    return z_stat, p_value, conv_a, conv_b


# =================================================================
# STEP 3: CONFIDENCE INTERVALS
# =================================================================

def confidence_intervals(results_a, results_b, confidence=0.95):
    """
    Computes confidence intervals for each campaign's true conversion rate.

    A 95% CI means: if we ran this experiment 100 times,
    the true conversion rate would fall within this range 95 times.
    """
    z_crit = norm.ppf((1 + confidence) / 2)   # 1.96 for 95%

    def ci(results):
        p = results.mean()
        se = np.sqrt(p * (1 - p) / len(results))
        return p - z_crit * se, p + z_crit * se

    ci_a = ci(results_a)
    ci_b = ci(results_b)

    print("\n" + "=" * 60)
    print("CONFIDENCE INTERVALS (95%)")
    print("=" * 60)
    print(f"  Campaign A: {results_a.mean():.2%}  [{ci_a[0]:.2%},  {ci_a[1]:.2%}]")
    print(f"  Campaign B: {results_b.mean():.2%}  [{ci_b[0]:.2%},  {ci_b[1]:.2%}]")

    return ci_a, ci_b


# =================================================================
# STEP 4: EFFECT SIZE & PRACTICAL SIGNIFICANCE
# =================================================================

def effect_size(results_a, results_b):
    """
    Cohen's h measures the practical size of the difference.
    Statistical significance doesn't always mean business significance.

    Cohen's h < 0.2  → small effect
    Cohen's h 0.2–0.5 → medium effect
    Cohen's h > 0.5  → large effect
    """
    phi_a = 2 * np.arcsin(np.sqrt(results_a.mean()))
    phi_b = 2 * np.arcsin(np.sqrt(results_b.mean()))
    h = abs(phi_b - phi_a)

    lift = results_b.mean() - results_a.mean()
    relative_lift = lift / results_a.mean()

    print("\n" + "=" * 60)
    print("EFFECT SIZE & BUSINESS IMPACT")
    print("=" * 60)
    print(f"  Absolute lift    : {lift:.2%} (percentage points)")
    print(f"  Relative lift    : {relative_lift:.1%} improvement over baseline")
    print(f"  Cohen's h        : {h:.4f}  ({'small' if h < 0.2 else 'medium' if h < 0.5 else 'large'} effect)")

    # Estimate business value
    assumed_leads = 50000
    extra_conversions = int(assumed_leads * lift)
    print(f"\n  Business estimate: if sent to {assumed_leads:,} leads,")
    print(f"  Campaign B would generate ~{extra_conversions:,} additional conversions")

    return h, lift, relative_lift


# =================================================================
# STEP 5: PLOT
# =================================================================

def plot_results(results_a, results_b, ci_a, ci_b, p_value, z_stat):
    """Generates a 3-panel A/B test report."""
    conv_a, conv_b = results_a.mean(), results_b.mean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('A/B Test Report — Email Campaign Analysis', fontsize=14, fontweight='bold')

    # Panel 1: Conversion rates + confidence intervals
    campaigns = ['Campaign A\n(Control)', 'Campaign B\n(Variant)']
    rates = [conv_a, conv_b]
    errors = [[conv_a - ci_a[0], conv_b - ci_b[0]],
              [ci_a[1] - conv_a, ci_b[1] - conv_b]]

    colors = ['#3498db', '#2ecc71']
    bars = axes[0].bar(campaigns, [r * 100 for r in rates], color=colors,
                       edgecolor='white', width=0.4)
    axes[0].errorbar(campaigns, [r * 100 for r in rates],
                     yerr=[[e * 100 for e in errors[0]], [e * 100 for e in errors[1]]],
                     fmt='none', color='black', capsize=6, capthick=2, linewidth=2)
    axes[0].set_title('Conversion Rates\n(95% Confidence Intervals)', fontweight='bold')
    axes[0].set_ylabel('Conversion Rate (%)')
    axes[0].set_ylim(0, max(rates) * 100 * 1.4)
    for bar, rate in zip(bars, rates):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f'{rate:.2%}', ha='center', fontsize=11, fontweight='bold')

    sig_label = f"p = {p_value:.4f} {'✓ SIGNIFICANT' if p_value < 0.05 else '✗ NOT SIGNIFICANT'}"
    axes[0].text(0.5, 0.95, sig_label, ha='center', va='top',
                 transform=axes[0].transAxes, fontsize=9,
                 color='green' if p_value < 0.05 else 'red')

    # Panel 2: Z distribution
    x = np.linspace(-4, 4, 500)
    y = norm.pdf(x)
    axes[1].plot(x, y, 'k-', linewidth=2)
    axes[1].fill_between(x, y, where=(x >= 1.645), color='#e74c3c', alpha=0.4,
                          label='Rejection region (α=0.05)')
    axes[1].axvline(z_stat, color='#2ecc71', linewidth=2.5, linestyle='--',
                    label=f'Observed z = {z_stat:.2f}')
    axes[1].set_title('Z-Distribution\n(One-Tailed Test)', fontweight='bold')
    axes[1].set_xlabel('Z-statistic')
    axes[1].set_ylabel('Probability Density')
    axes[1].legend(fontsize=8)

    # Panel 3: Sample conversion funnel
    funnel_data = {
        'Sent': [len(results_a), len(results_b)],
        'Converted': [results_a.sum(), results_b.sum()],
        'Not Converted': [len(results_a) - results_a.sum(),
                          len(results_b) - results_b.sum()]
    }
    x_pos = np.arange(2)
    axes[2].bar(x_pos, funnel_data['Converted'], color=['#3498db', '#2ecc71'],
                label='Converted', edgecolor='white')
    axes[2].bar(x_pos, funnel_data['Not Converted'],
                bottom=funnel_data['Converted'],
                color=['#aed6f1', '#a9dfbf'], label='Not Converted', edgecolor='white')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(['Campaign A', 'Campaign B'])
    axes[2].set_title('Conversion Breakdown\n(Stacked)', fontweight='bold')
    axes[2].set_ylabel('Number of Users')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('ab_test_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved: ab_test_results.png")


# =================================================================
# MAIN
# =================================================================

def main():
    print("\n" + "=" * 60)
    print("A/B TEST ANALYSIS — Email Campaign Comparison")
    print("=" * 60 + "\n")

    # Simulate experiment
    df, results_a, results_b = simulate_ab_test(
        n_a=5000, n_b=5000,
        conv_a=0.32,   # Campaign A true rate: 32%
        conv_b=0.37    # Campaign B true rate: 37% (5pp lift)
    )

    # Run statistical tests
    z_stat, p_value, conv_a, conv_b = run_z_test(results_a, results_b)
    ci_a, ci_b = confidence_intervals(results_a, results_b)
    h, lift, rel_lift = effect_size(results_a, results_b)
    plot_results(results_a, results_b, ci_a, ci_b, p_value, z_stat)

    print("\n" + "=" * 60)
    print("FINAL RECOMMENDATION")
    print("=" * 60)
    if p_value < 0.05:
        print(f"  ✓ Campaign B wins with {conv_b:.2%} vs {conv_a:.2%} conversion rate")
        print(f"  ✓ {rel_lift:.1%} relative improvement, statistically confirmed (p={p_value:.4f})")
        print(f"  ✓ Deploy Campaign B to remaining audience immediately")
    else:
        print(f"  ✗ Insufficient evidence to declare a winner (p={p_value:.4f})")
        print(f"  ✗ Collect more data or redesign Campaign B before rollout")


if __name__ == "__main__":
    main()
