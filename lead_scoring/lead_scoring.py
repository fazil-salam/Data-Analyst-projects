"""
=================================================================
Project  : Lead Scoring — Applicant Risk & Intent Segmentation
File     : lead_scoring.py
Author   : Abdul Fazil Abdul Salam
Date     : 2024-11-18
Version  : 1.0
Purpose  : Builds and compares Logistic Regression and XGBoost
           models to score applicants by enrollment probability.
           Outputs a CRM-ready CSV with HOT / WARM / COLD segment
           labels so counsellors can prioritize high-intent leads.
=================================================================

=================================================================
PROJECT 6: Lead Scoring — Applicant Risk & Intent Segmentation
=================================================================

WHAT THIS PROJECT DOES:
  Builds supervised ML models to score each applicant by their
  likelihood of enrolling. This mirrors the IDP workflow of
  segmenting applicants so counsellors prioritize high-intent leads.

  Two models trained and compared:
    1. Logistic Regression  — fast, interpretable, good baseline
    2. Gradient Boosting    — higher accuracy, handles non-linearity

  Output: each applicant gets a probability score (0–1) and
  a segment label (HOT / WARM / COLD) used by the CRM.

CONCEPTS:
  Logistic Regression : outputs P(enroll) using a linear decision boundary
  Gradient Boosting   : builds many weak trees, corrects errors step-by-step
  Feature Importance  : which inputs drive the model's decisions?
  CRM Integration     : scored list exported as CSV for counsellor teams

HOW TO RUN:
  pip install pandas numpy scikit-learn xgboost matplotlib
  python lead_scoring.py

OUTPUT:
  lead_scores.csv        : scored applicant list (CRM-ready export)
  feature_importance.png : which features drive enrollment
=================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

np.random.seed(42)


# =================================================================
# STEP 1: GENERATE APPLICANT DATA
# =================================================================

def generate_applicant_data(n=3000):
    """
    Generates synthetic applicant records.
    Features are designed to have clear, learnable relationships
    with enrollment outcome — mimicking real IDP applicant data.
    """
    records = []
    regions  = ['Ontario', 'Quebec', 'BC', 'Alberta', 'International']
    programs = ['MBA', 'MEngineering', 'MSc', 'MData', 'MFinance']
    degrees  = ['Bachelor', 'Diploma', 'Other']

    n_enrolled     = int(n * 0.37)   # ~37% enrollment rate
    n_not_enrolled = n - n_enrolled

    # ── Enrolled students: higher GPA, English, faster response ──
    for enrolled, count in [(1, n_enrolled), (0, n_not_enrolled)]:
        for _ in range(count):
            region  = np.random.choice(regions)
            program = np.random.choice(programs)
            degree  = np.random.choice(degrees, p=[0.60, 0.30, 0.10])

            if enrolled == 1:
                gpa           = round(np.clip(np.random.normal(3.5, 0.3), 2.0, 4.0), 2)
                english       = float(np.clip(np.random.normal(90, 8), 50, 120))
                app_score     = float(np.clip(np.random.normal(75, 10), 40, 100))
                response_days = int(np.clip(np.random.normal(10, 6), 1, 30))
                n_apps        = np.random.randint(1, 4)
            else:
                gpa           = round(np.clip(np.random.normal(2.8, 0.4), 2.0, 4.0), 2)
                english       = float(np.clip(np.random.normal(72, 10), 40, 110))
                app_score     = float(np.clip(np.random.normal(58, 12), 40, 100))
                response_days = int(np.clip(np.random.normal(38, 14), 5, 60))
                n_apps        = np.random.randint(2, 6)

            records.append({
                'applicant_id':     f"APP{1000 + len(records)}",
                'region':           region,
                'program':          program,
                'prior_degree':     degree,
                'gpa':              gpa,
                'english_score':    round(english, 1),
                'app_score':        app_score,
                'num_applications': n_apps,
                'days_to_respond':  response_days,
                'enrolled':         enrolled,
            })

    df = pd.DataFrame(records)
    print(f"Dataset  : {len(df):,} applicants")
    print(f"Enrolled : {df['enrolled'].sum():,} ({df['enrolled'].mean():.1%})\n")
    return df


# =================================================================
# STEP 2: PREPROCESS
# =================================================================

def preprocess(df):
    """
    Encodes categoricals, scales numerics, splits train/test.
    Returns encoders + scaler so they can be reused at scoring time.
    """
    df = df.copy()

    # Fit label encoders
    encoders = {}
    for col in ['region', 'program', 'prior_degree']:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col])
        encoders[col] = le

    feature_cols = [
        'gpa', 'english_score', 'app_score',
        'num_applications', 'days_to_respond',
        'region_enc', 'program_enc', 'prior_degree_enc'
    ]

    X = df[feature_cols]
    y = df['enrolled']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return X_train_sc, X_test_sc, y_train, y_test, feature_cols, scaler, encoders, df


# =================================================================
# STEP 3: TRAIN
# =================================================================

def train_models(X_train, y_train):
    """Trains Logistic Regression and XGBoost; prints CV AUC."""
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    lr.fit(X_train, y_train)
    lr_cv = cross_val_score(lr, X_train, y_train, cv=5, scoring='roc_auc').mean()
    print(f"  5-fold CV AUC-ROC : {lr_cv:.4f}")

    print("\nTraining XGBoost (Gradient Boosting)...")
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=3, gamma=0.1,
        random_state=42, eval_metric='logloss', verbosity=0
    )
    xgb.fit(X_train, y_train)
    xgb_cv = cross_val_score(xgb, X_train, y_train, cv=5, scoring='roc_auc').mean()
    print(f"  5-fold CV AUC-ROC : {xgb_cv:.4f}")

    return lr, xgb


# =================================================================
# STEP 4: EVALUATE
# =================================================================

def evaluate(lr, xgb, X_test, y_test):
    """Prints classification report and AUC for both models."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for name, model in [("Logistic Regression", lr), ("XGBoost", xgb)]:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(f"\n── {name}  (AUC-ROC: {auc:.4f}) ──")
        print(classification_report(y_test, y_pred,
                                     target_names=['Not Enrolled', 'Enrolled']))


# =================================================================
# STEP 5: SCORE ALL APPLICANTS + CRM EXPORT
# =================================================================

def score_and_export(df_encoded, xgb, feature_cols, scaler):
    """
    Uses the SAME encoders and scaler from training to score all applicants.
    Segments each applicant into HOT / WARM / COLD for CRM priority routing.
    """
    X_all = df_encoded[feature_cols].values
    X_all_sc = scaler.transform(X_all)
    scores = xgb.predict_proba(X_all_sc)[:, 1]

    output = df_encoded[['applicant_id', 'region', 'program',
                          'gpa', 'english_score', 'enrolled']].copy()
    output['enrollment_probability'] = np.round(scores, 4)
    output['crm_segment'] = pd.cut(
        scores,
        bins=[0.0, 0.35, 0.65, 1.01],
        labels=['COLD', 'WARM', 'HOT']
    )
    output = output.sort_values('enrollment_probability', ascending=False)
    output.to_csv('lead_scores.csv', index=False)

    print("\nCRM Segment Distribution:")
    print(output['crm_segment'].value_counts().sort_index().to_string())
    print(f"\nTop 5 HOT leads (counsellors should contact first):")
    print(output.head(5)[['applicant_id', 'region', 'gpa',
                            'enrollment_probability', 'crm_segment']].to_string(index=False))
    print(f"\nSaved: lead_scores.csv  ({len(output):,} applicants scored)")


# =================================================================
# STEP 6: FEATURE IMPORTANCE PLOT
# =================================================================

def plot_importance(xgb, feature_cols):
    importance = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values()

    plt.figure(figsize=(8, 5))
    colors = ['#2ecc71' if v > importance.median() else 'steelblue'
              for v in importance.values]
    importance.plot(kind='barh', color=colors, edgecolor='white')
    plt.title('XGBoost Feature Importance — Enrollment Prediction', fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.close()
    print("Saved: feature_importance.png")


# =================================================================
# MAIN
# =================================================================

def main():
    print("\n" + "=" * 60)
    print("LEAD SCORING — Applicant Risk & Intent Segmentation")
    print("=" * 60 + "\n")

    df = generate_applicant_data(n=3000)
    X_train, X_test, y_train, y_test, feature_cols, scaler, encoders, df_enc = preprocess(df)
    lr, xgb = train_models(X_train, y_train)
    evaluate(lr, xgb, X_test, y_test)
    score_and_export(df_enc, xgb, feature_cols, scaler)
    plot_importance(xgb, feature_cols)

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    print("  lead_scores.csv        : CRM-ready scored applicant list")
    print("  feature_importance.png : which features drive enrollment")


if __name__ == "__main__":
    main()
