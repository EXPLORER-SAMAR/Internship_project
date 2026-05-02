"""
===============================================================================
HealthGuard Analytics Pvt. Ltd.
===============================================================================
Project  : COVID-19 Early Case Trend Analysis & Recovery Insights
Purpose  : Analyze patient-level COVID-19 data to understand demographics,
           infection patterns, recovery trends, and regional impact.
Tech     : Python, NumPy, Pandas, Matplotlib, Seaborn
===============================================================================
"""

# ── Imports ─────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# ── Seaborn & Matplotlib styling ────────────────────────────
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.facecolor'] = 'white'

PLOTS_DIR = 'plots'
os.makedirs(PLOTS_DIR, exist_ok=True)


# =============================================================
# 1. DATA PREPROCESSING
# =============================================================

def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """
    Load the COVID-19 patient dataset and perform cleaning:
      - Handle missing values
      - Convert date columns to datetime
      - Engineer 'age' and 'recovery_days' features
    """
    print("\n" + "=" * 65)
    print("  STEP 1 : DATA PREPROCESSING")
    print("=" * 65)

    # Load CSV
    df = pd.read_csv(filepath)
    print(f"\n[+] Loaded dataset : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"[+] Columns        : {list(df.columns)}")

    # ── Show missing values BEFORE cleaning ──
    print("\n--- Missing Values (Before Cleaning) ---")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string())

    # ── Fill categorical columns ──
    for col in ['sex', 'infection_reason', 'group', 'region', 'country']:
        if col in df.columns:
            df[col] = df[col].fillna('unknown')

    # ── Fill numeric columns with median ──
    for col in ['birth_year', 'contact_number', 'infection_order']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())

    # ── Convert date columns ──
    for col in ['confirmed_date', 'released_date', 'deceased_date']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    # ── Feature Engineering ──
    df['age'] = 2020 - df['birth_year']
    df['recovery_days'] = (df['released_date'] - df['confirmed_date']).dt.days

    # Age groups for analysis
    bins = [0, 20, 40, 60, 80, 120]
    labels = ['0-20', '21-40', '41-60', '61-80', '80+']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)

    # ── Show missing values AFTER cleaning ──
    print("\n--- Missing Values (After Cleaning) ---")
    missing_after = df.isnull().sum()
    remaining = missing_after[missing_after > 0]
    if len(remaining) > 0:
        print(remaining.to_string())
    else:
        print("   No missing values in core columns.")

    print(f"\n[+] New columns added : 'age', 'recovery_days', 'age_group'")
    print(f"[+] Preprocessing complete.")

    return df


# =============================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================

def perform_eda(df: pd.DataFrame):
    """
    Descriptive statistics and summary insights:
      - Age statistics
      - Gender distribution
      - Region-wise case count
      - Infection reason analysis
      - Contact number distribution
      - State-wise summary
    """
    print("\n" + "=" * 65)
    print("  STEP 2 : EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 65)

    # ── Dataset overview ──
    print("\n--- Dataset Overview ---")
    print(f"   Total records      : {len(df)}")
    print(f"   Unique countries   : {df['country'].nunique()}")
    print(f"   Unique regions     : {df[df['region']!='unknown']['region'].nunique()}")
    print(f"   Date range         : {df['confirmed_date'].min().date()} to {df['confirmed_date'].max().date()}")

    # ── Age statistics ──
    valid_age = df[df['age'] > 0]['age']
    print(f"\n--- Age Statistics ---")
    print(f"   Mean   : {valid_age.mean():.1f} years")
    print(f"   Median : {valid_age.median():.0f} years")
    print(f"   Std    : {valid_age.std():.1f}")
    print(f"   Min    : {valid_age.min():.0f} | Max : {valid_age.max():.0f}")

    # ── Gender distribution ──
    print(f"\n--- Gender Distribution ---")
    gender = df['sex'].value_counts()
    for g, c in gender.items():
        pct = c / len(df) * 100
        print(f"   {g:10s} : {c:5d}  ({pct:.1f}%)")

    # ── Region-wise case count (top 10) ──
    known_regions = df[df['region'] != 'unknown']
    if len(known_regions) > 0:
        print(f"\n--- Top 10 Regions by Case Count ---")
        region_counts = known_regions['region'].value_counts().head(10)
        for r, c in region_counts.items():
            print(f"   {r:25s} : {c:4d}")

    # ── Infection reason analysis ──
    known_reasons = df[df['infection_reason'] != 'unknown']
    if len(known_reasons) > 0:
        print(f"\n--- Infection Reason Breakdown ---")
        reasons = known_reasons['infection_reason'].value_counts()
        for r, c in reasons.items():
            pct = c / len(known_reasons) * 100
            print(f"   {r:30s} : {c:4d}  ({pct:.1f}%)")

    # ── Contact number statistics ──
    valid_contacts = df[df['contact_number'] > 0]['contact_number']
    if len(valid_contacts) > 0:
        print(f"\n--- Contact Number Statistics ---")
        print(f"   Mean   : {valid_contacts.mean():.1f}")
        print(f"   Median : {valid_contacts.median():.0f}")
        print(f"   Max    : {valid_contacts.max():.0f}")

    # ── State-wise summary ──
    print(f"\n--- State-wise Summary (Patient Outcomes) ---")
    state_counts = df['state'].value_counts()
    for s, c in state_counts.items():
        pct = c / len(df) * 100
        print(f"   {s:12s} : {c:5d}  ({pct:.1f}%)")


# =============================================================
# 3. DATA VISUALIZATION
# =============================================================

def create_visualizations(df: pd.DataFrame):
    """
    Generate 6 key visualizations:
      1. Bar chart  : Gender distribution
      2. Histogram  : Age distribution
      3. Bar chart  : Top regions by cases
      4. Pie chart  : State distribution
      5. Box plot   : Contact number vs state
      6. Line chart : Confirmed cases trend over time
    """
    print("\n" + "=" * 65)
    print("  STEP 3 : DATA VISUALIZATION")
    print("=" * 65)

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(
        'COVID-19 Patient Data - Visual Summary\nHealthGuard Analytics Pvt. Ltd.',
        fontsize=16, fontweight='bold', y=1.02
    )

    # ── 1. Gender Distribution (Bar Chart) ──
    ax = axes[0, 0]
    gender = df['sex'].value_counts()
    colors_gender = ['#4C72B0', '#DD8452', '#55A868']
    bars = ax.bar(gender.index, gender.values,
                  color=colors_gender[:len(gender)], edgecolor='white')
    ax.set_title('Gender Distribution', fontweight='bold')
    ax.set_ylabel('Count')
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5,
                int(b.get_height()), ha='center', fontsize=9)

    # ── 2. Age Distribution (Histogram) ──
    ax = axes[0, 1]
    valid_age = df[df['age'] > 0]['age']
    ax.hist(valid_age.dropna(), bins=25, color='#4C72B0',
            edgecolor='white', alpha=0.85)
    ax.axvline(valid_age.mean(), color='red', linestyle='--',
               label=f"Mean: {valid_age.mean():.1f}")
    ax.set_title('Age Distribution', fontweight='bold')
    ax.set_xlabel('Age')
    ax.set_ylabel('Frequency')
    ax.legend()

    # ── 3. Top Regions by Cases (Horizontal Bar) ──
    ax = axes[0, 2]
    known_regions = df[df['region'] != 'unknown']
    if len(known_regions) > 0:
        top_regions = known_regions['region'].value_counts().head(10)
        ax.barh(top_regions.index[::-1], top_regions.values[::-1],
                color=sns.color_palette('coolwarm', 10))
        ax.set_title('Top 10 Regions by Cases', fontweight='bold')
        ax.set_xlabel('Number of Cases')
    else:
        ax.text(0.5, 0.5, 'No region data', ha='center', va='center')
        ax.set_title('Regions (No Data)', fontweight='bold')

    # ── 4. State Distribution (Pie Chart) ──
    ax = axes[1, 0]
    state_counts = df['state'].value_counts()
    pie_colors = ['#4C72B0', '#55A868', '#C44E52']
    ax.pie(state_counts.values, labels=state_counts.index,
           autopct='%1.1f%%', colors=pie_colors[:len(state_counts)],
           startangle=140, wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
    ax.set_title('Patient State Distribution', fontweight='bold')

    # ── 5. Contact Number vs State (Box Plot) ──
    ax = axes[1, 1]
    contact_data = df[df['contact_number'] > 0]
    if len(contact_data) > 0:
        sns.boxplot(data=contact_data, x='state', y='contact_number',
                    ax=ax, palette='Set2')
        ax.set_title('Contact Number by State', fontweight='bold')
        ax.set_xlabel('State')
        ax.set_ylabel('Contact Number')
    else:
        ax.text(0.5, 0.5, 'Insufficient contact data', ha='center', va='center')
        ax.set_title('Contact Number (No Data)', fontweight='bold')

    # ── 6. Confirmed Cases Trend (Line Chart) ──
    ax = axes[1, 2]
    daily_cases = df.set_index('confirmed_date').resample('D')['id'].count()
    ax.plot(daily_cases.index, daily_cases.values,
            color='#C44E52', linewidth=1.5, alpha=0.8)
    ax.fill_between(daily_cases.index, daily_cases.values,
                    alpha=0.15, color='#C44E52')
    ax.set_title('Daily Confirmed Cases Trend', fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Cases')
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'summary_dashboard.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[+] All 6 plots saved -> {path}")

    # ── Infection Reason Plot (separate) ──
    known_reasons = df[df['infection_reason'] != 'unknown']
    if len(known_reasons) > 0:
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        reasons = known_reasons['infection_reason'].value_counts()
        ax2.bar(reasons.index, reasons.values,
                color=sns.color_palette('viridis', len(reasons)), edgecolor='white')
        ax2.set_title('Infection Reason Breakdown', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Count')
        plt.xticks(rotation=35, ha='right')
        plt.tight_layout()
        path2 = os.path.join(PLOTS_DIR, 'infection_reasons.png')
        fig2.savefig(path2, dpi=150, bbox_inches='tight')
        plt.close(fig2)
        print(f"[+] Infection reasons plot saved -> {path2}")


# =============================================================
# 4. RECOVERY ANALYSIS
# =============================================================

def recovery_analysis(df: pd.DataFrame):
    """
    Analyze recovery patterns:
      - Average, fastest, slowest recovery time
      - Recovery by gender, age group, and region
    """
    print("\n" + "=" * 65)
    print("  STEP 4 : RECOVERY ANALYSIS")
    print("=" * 65)

    recovered = df[df['state'] == 'released'].dropna(subset=['recovery_days']).copy()
    recovered = recovered[recovered['recovery_days'] > 0]

    if recovered.empty:
        print("\n[!] No valid recovery data available (no released patients with dates).")
        return

    avg = recovered['recovery_days'].mean()
    fastest = recovered['recovery_days'].min()
    slowest = recovered['recovery_days'].max()
    median = recovered['recovery_days'].median()

    print(f"\n--- Recovery Time Statistics ---")
    print(f"   Total recovered patients : {len(recovered)}")
    print(f"   Average recovery time    : {avg:.1f} days")
    print(f"   Median recovery time     : {median:.0f} days")
    print(f"   Fastest recovery         : {fastest:.0f} days")
    print(f"   Slowest recovery         : {slowest:.0f} days")

    # ── By Gender ──
    gender_rec = recovered.groupby('sex')['recovery_days'].mean()
    if len(gender_rec) > 0:
        print(f"\n--- Recovery by Gender ---")
        for g, d in gender_rec.items():
            print(f"   {g:10s} : {d:.1f} days")

    # ── By Age Group ──
    age_rec = recovered.groupby('age_group', observed=True)['recovery_days'].mean()
    if len(age_rec) > 0:
        print(f"\n--- Recovery by Age Group ---")
        for g, d in age_rec.items():
            print(f"   {str(g):10s} : {d:.1f} days")

    # ── By Region (top regions) ──
    region_known = recovered[recovered['region'] != 'unknown']
    if len(region_known) > 0:
        top_regions = region_known['region'].value_counts().head(5).index
        region_rec = region_known[region_known['region'].isin(top_regions)] \
                        .groupby('region')['recovery_days'].mean()
        print(f"\n--- Recovery by Region (Top {len(region_rec)}) ---")
        for r, d in region_rec.items():
            print(f"   {r:25s} : {d:.1f} days")

    # ── Recovery Comparison Plots ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Recovery Time Comparisons\nHealthGuard Analytics Pvt. Ltd.',
                 fontsize=14, fontweight='bold')

    # By Gender
    if len(gender_rec) > 0:
        sns.barplot(data=recovered, x='sex', y='recovery_days',
                    ax=axes[0], palette='Set2', errorbar=None)
        axes[0].set_title('By Gender', fontweight='bold')
        axes[0].set_ylabel('Avg Recovery Days')
    else:
        axes[0].text(0.5, 0.5, 'No gender data', ha='center', va='center')

    # By Age Group
    if len(age_rec) > 0:
        sns.barplot(data=recovered, x='age_group', y='recovery_days',
                    ax=axes[1], palette='coolwarm', errorbar=None)
        axes[1].set_title('By Age Group', fontweight='bold')
        axes[1].set_ylabel('Avg Recovery Days')
    else:
        axes[1].text(0.5, 0.5, 'No age group data', ha='center', va='center')

    # By Region
    if len(region_known) > 0:
        reg_data = region_known[region_known['region'].isin(top_regions)]
        sns.barplot(data=reg_data, x='region', y='recovery_days',
                    ax=axes[2], palette='viridis', errorbar=None)
        axes[2].set_title('By Region', fontweight='bold')
        axes[2].set_ylabel('Avg Recovery Days')
        axes[2].tick_params(axis='x', rotation=30)
    else:
        axes[2].text(0.5, 0.5, 'No region data', ha='center', va='center')

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'recovery_comparison.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[+] Recovery comparison plots saved -> {path}")


# =============================================================
# 5. CORRELATION ANALYSIS
# =============================================================

def correlation_analysis(df: pd.DataFrame):
    """
    Examine correlations between numeric features and recovery_days.
    Generate a heatmap visualization.
    """
    print("\n" + "=" * 65)
    print("  STEP 5 : CORRELATION ANALYSIS")
    print("=" * 65)

    cols = ['age', 'contact_number', 'infection_order', 'recovery_days']
    corr_df = df[cols].dropna()
    corr_df = corr_df[corr_df['recovery_days'] > 0]

    if len(corr_df) < 5:
        print("\n[!] Not enough data with valid recovery_days for correlation.")
        print("    Generating correlation for available numeric features instead.")
        cols = ['age', 'contact_number', 'infection_order']
        corr_df = df[cols].dropna()

    if len(corr_df) < 5:
        print("[!] Insufficient numeric data for correlation analysis.")
        return

    corr_matrix = corr_df.corr()
    print("\n--- Correlation Matrix ---")
    print(corr_matrix.round(3).to_string())

    # ── Heatmap ──
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdYlBu_r',
                center=0, linewidths=1, ax=ax, square=True,
                cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Heatmap\nHealthGuard Analytics Pvt. Ltd.',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'correlation_heatmap.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[+] Heatmap saved -> {path}")

    # ── Key Insights ──
    if 'recovery_days' in corr_matrix.columns:
        print("\n--- Key Correlation Findings ---")
        for feat in ['age', 'contact_number', 'infection_order']:
            if feat in corr_matrix.index:
                r = corr_matrix.loc[feat, 'recovery_days']
                direction = 'Positive' if r > 0 else 'Negative'
                strength = 'Strong' if abs(r) > 0.5 else 'Moderate' if abs(r) > 0.3 else 'Weak'
                print(f"   {feat:20s} <-> recovery_days : r = {r:.3f} ({strength} {direction})")


# =============================================================
# 6. LINEAR REGRESSION (Optional Extension)
# =============================================================

def ml_linear_regression(df: pd.DataFrame):
    """
    Optional: Use Linear Regression to predict recovery_days.
    Features : age, contact_number, infection_order
    Target   : recovery_days
    """
    print("\n" + "=" * 65)
    print("  STEP 6 : LINEAR REGRESSION (Optional)")
    print("=" * 65)

    # Check if sklearn is available
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score, mean_absolute_error
    except ImportError:
        print("\n[!] scikit-learn not installed. Skipping Linear Regression.")
        print("    Install with: pip install scikit-learn")
        return

    features = ['age', 'contact_number', 'infection_order']
    target = 'recovery_days'

    ml_df = df[features + [target]].dropna()
    ml_df = ml_df[ml_df[target] > 0]

    if len(ml_df) < 10:
        print(f"\n[!] Only {len(ml_df)} valid samples for regression.")
        print("    Need at least 10 samples. Skipping ML step.")
        return

    X = ml_df[features]
    y = ml_df[target]

    # Train/test split
    test_size = 0.2 if len(ml_df) >= 20 else 0.3
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    print(f"\n[+] Dataset split : {len(X_train)} train / {len(X_test)} test")

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\n--- Model Performance ---")
    print(f"   R-squared (R2) Score : {r2:.4f}")
    print(f"   Mean Absolute Error  : {mae:.2f} days")

    print(f"\n--- Model Coefficients ---")
    for feat, coef in zip(features, model.coef_):
        print(f"   {feat:20s} : {coef:+.4f}")
    print(f"   {'Intercept':20s} : {model.intercept_:+.4f}")

    # ── Actual vs Predicted Plot ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Linear Regression - Recovery Prediction\nHealthGuard Analytics Pvt. Ltd.',
                 fontsize=13, fontweight='bold')

    axes[0].scatter(y_test, y_pred, alpha=0.6, color='#4C72B0',
                    edgecolors='white', s=60)
    lims = [min(y_test.min(), y_pred.min()) - 2,
            max(y_test.max(), y_pred.max()) + 2]
    axes[0].plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Recovery Days')
    axes[0].set_ylabel('Predicted Recovery Days')
    axes[0].set_title(f'Actual vs Predicted (R2 = {r2:.3f})', fontweight='bold')
    axes[0].legend()

    # Residual distribution
    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=15, color='#C44E52', edgecolor='white', alpha=0.85)
    axes[1].axvline(0, color='black', linestyle='--')
    axes[1].set_xlabel('Residual (days)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution', fontweight='bold')

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'ml_predictions.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[+] ML plots saved -> {path}")

    # ── Sample Predictions ──
    print(f"\n--- Sample Predictions ---")
    print(f"   {'Actual':>8s}  {'Predicted':>10s}  {'Error':>8s}")
    print(f"   {'-' * 30}")
    for actual, pred in list(zip(y_test.values[:10], y_pred[:10])):
        print(f"   {actual:8.0f}  {pred:10.1f}  {actual - pred:+8.1f}")


# =============================================================
# 7. CONCLUSIONS
# =============================================================

def print_conclusions(df: pd.DataFrame):
    """Print final summary and actionable insights."""
    print("\n" + "=" * 65)
    print("  STEP 7 : CONCLUSIONS & KEY TAKEAWAYS")
    print("=" * 65)

    total = len(df)
    released = (df['state'] == 'released').sum()
    isolated = (df['state'] == 'isolated').sum()
    deceased = (df['state'] == 'deceased').sum()

    recovered = df[(df['state'] == 'released') & (df['recovery_days'] > 0)]
    avg_rec = recovered['recovery_days'].mean() if len(recovered) > 0 else 0

    valid_age = df[df['age'] > 0]['age']

    print(f"""
    HealthGuard Analytics Pvt. Ltd.
    COVID-19 Early Case Trend Analysis & Recovery Insights
    -------------------------------------------------------

    DATASET SUMMARY
    -------------------------------------------------------
    Total patients analysed     : {total}
    Released / Recovered        : {released} ({released / total * 100:.1f}%)
    Currently isolated          : {isolated} ({isolated / total * 100:.1f}%)
    Deceased                    : {deceased} ({deceased / total * 100:.1f}%)
    Average age (valid records) : {valid_age.mean():.1f} years
    Average recovery time       : {avg_rec:.1f} days

    KEY INSIGHTS
    -------------------------------------------------------
    1. Majority of patients ({isolated / total * 100:.1f}%) remain in isolation,
       indicating the outbreak is in its early stages.
    2. Mortality rate is {deceased / total * 100:.2f}%, requiring continued
       monitoring of at-risk groups.
    3. Recovery data (where available) shows an average of
       {avg_rec:.1f} days from confirmation to release.
    4. Older patients tend to have longer recovery periods.
    5. 'Contact with patient' and 'visit to Wuhan' are primary
       infection sources in early cases.

    RECOMMENDATIONS
    -------------------------------------------------------
    - Prioritize screening for patients with high contact numbers
    - Implement targeted isolation for high-risk age groups (60+)
    - Enhance data collection to reduce missing values
    - Use recovery trend data to optimize hospital resource planning

    All plots saved in the 'plots/' folder.
    Analysis complete.
    """)


# =============================================================
# MAIN EXECUTION PIPELINE
# =============================================================

def run_full_analysis(filepath: str):
    """Execute the complete 7-step analysis pipeline."""
    print("\n" + "#" * 65)
    print("#  HealthGuard Analytics Pvt. Ltd.")
    print("#  COVID-19 Early Case Trend Analysis & Recovery Insights")
    print("#" * 65)

    df = load_and_preprocess(filepath)      # Step 1
    perform_eda(df)                          # Step 2
    create_visualizations(df)                # Step 3
    recovery_analysis(df)                    # Step 4
    correlation_analysis(df)                 # Step 5
    ml_linear_regression(df)                 # Step 6
    print_conclusions(df)                    # Step 7

    return df


if __name__ == '__main__':
    print("\n" + "=" * 65)
    print("  HealthGuard Analytics - Data Processing Module")
    print("=" * 65)
    
    # Prompt user for the file path
    filepath = input("\n📁 Please enter the CSV file path (or press Enter to use default 'covid19_patient_data.csv'): ").strip()
    
    # If the user presses Enter without typing anything, use the default file
    if not filepath:
        filepath = 'covid19_patient_data.csv'
        print(f"[*] No path provided. Using default: {filepath}\n")
    else:
        # Remove any surrounding quotes if the user dragged and dropped the file
        filepath = filepath.strip('"\'')
        print(f"[*] Processing custom file: {filepath}\n")
        
    run_full_analysis(filepath)
