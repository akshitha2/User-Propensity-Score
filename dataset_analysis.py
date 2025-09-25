"""
Dataset Analysis Script for Engagement Propensity Data

This script provides analysis and insights into the generated engagement propensity dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_and_analyze_dataset():
    """Load and analyze the engagement propensity dataset"""
    
    # Load the dataset
    file_path = Path(__file__).parent / "engagement_propensity_dataset.csv"
    df = pd.read_csv(file_path)
    
    print("="*60)
    print("ENGAGEMENT PROPENSITY DATASET ANALYSIS")
    print("="*60)
    
    # Basic information
    print(f"\nDataset Overview:")
    print(f"Shape: {df.shape}")
    print(f"Features: {df.shape[1] - 2}")  # Excluding user_id and target
    print(f"Samples: {df.shape[0]:,}")
    
    # Target variable analysis
    print(f"\nTarget Variable Analysis:")
    target_counts = df['high_engagement_propensity'].value_counts()
    print(f"High Engagement Users: {target_counts[1]:,} ({target_counts[1]/len(df)*100:.1f}%)")
    print(f"Low Engagement Users: {target_counts[0]:,} ({target_counts[0]/len(df)*100:.1f}%)")
    
    # Feature statistics
    print(f"\nFeature Categories and Sample Statistics:")
    print("-" * 50)
    
    # Numeric features (excluding user_id)
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f != 'user_id']
    
    # Group features by category
    feature_groups = {
        'Demographics': ['age', 'registration_days'],
        'Engagement Metrics': ['total_sessions', 'avg_session_duration_mins', 'pages_per_session', 
                              'session_frequency', 'engagement_rate'],
        'Content Interactions': ['total_clicks', 'total_views', 'total_shares', 'total_comments', 
                               'total_likes', 'social_shares_received'],
        'Temporal Patterns': ['days_since_last_activity', 'weekend_activity_ratio', 
                            'evening_activity_ratio', 'consecutive_active_days'],
        'User Behavior': ['mobile_usage_ratio', 'notifications_enabled', 'avg_scroll_depth_pct', 
                        'video_completion_rate'],
        'Social Features': ['follower_count', 'following_count'],
        'Content Preferences': ['content_length_short', 'content_length_medium', 'content_length_long']
    }
    
    for category, features in feature_groups.items():
        print(f"\n{category}:")
        for feature in features:
            if feature in df.columns:
                stats = df[feature].describe()
                print(f"  {feature:25} | Mean: {stats['mean']:8.2f} | Std: {stats['std']:8.2f} | Range: [{stats['min']:6.1f}, {stats['max']:6.1f}]")
    
    # Correlation with target
    print(f"\nFeatures Most Correlated with High Engagement:")
    print("-" * 50)
    correlations = []
    for feature in numeric_features:
        if feature not in ['high_engagement_propensity', 'engagement_propensity_score']:
            corr = df[feature].corr(df['high_engagement_propensity'])
            correlations.append((feature, corr))
    
    # Sort by absolute correlation
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for feature, corr in correlations[:10]:
        print(f"  {feature:25} | Correlation: {corr:7.3f}")
    
    # Missing values check
    print(f"\nMissing Values:")
    print("-" * 30)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  No missing values found ✓")
    else:
        print(missing[missing > 0])
    
    # Data types
    print(f"\nData Types:")
    print("-" * 30)
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"  {dtype}: {count} features")
    
    return df

def create_feature_importance_plot(df):
    """Create a plot showing feature correlations with target"""
    
    # Calculate correlations
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f not in ['user_id', 'high_engagement_propensity', 'engagement_propensity_score']]
    
    correlations = []
    for feature in numeric_features:
        corr = df[feature].corr(df['high_engagement_propensity'])
        correlations.append((feature, corr))
    
    # Sort by absolute correlation
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Take top 15 features
    top_correlations = correlations[:15]
    features, corr_values = zip(*top_correlations)
    
    # Create plot
    plt.figure(figsize=(12, 8))
    colors = ['red' if x < 0 else 'green' for x in corr_values]
    bars = plt.barh(range(len(features)), corr_values, color=colors, alpha=0.7)
    
    plt.yticks(range(len(features)), features)
    plt.xlabel('Correlation with High Engagement Propensity')
    plt.title('Top 15 Features by Correlation with Engagement Propensity')
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, corr_values):
        plt.text(value + (0.01 if value >= 0 else -0.01), bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', ha='left' if value >= 0 else 'right', va='center')
    
    plt.tight_layout()
    plt.savefig('feature_correlations.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_sample_modeling_code():
    """Generate sample code for building a propensity model"""
    
    code = '''
# Sample Modeling Code for Engagement Propensity
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

# Load the dataset
df = pd.read_csv('engagement_propensity_dataset.csv')

# Define features (exclude user_id and target variables)
feature_cols = [col for col in df.columns if col not in ['user_id', 'high_engagement_propensity', 'engagement_propensity_score']]
X = df[feature_cols]
y = df['high_engagement_propensity']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features for logistic regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Try multiple models
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

results = {}
for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_pred_proba)
    results[name] = {'model': model, 'auc': auc}
    print(f"{name} AUC: {auc:.3f}")

# Select best model
best_model_name = max(results.keys(), key=lambda k: results[k]['auc'])
best_model = results[best_model_name]['model']
print(f"\\nBest Model: {best_model_name}")

# Feature importance (for tree-based models)
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
'''
    
    # Save to file
    with open('sample_modeling_code.py', 'w') as f:
        f.write(code)
    
    print("\nSample modeling code saved to 'sample_modeling_code.py'")
    return code

if __name__ == "__main__":
    # Load and analyze the dataset
    df = load_and_analyze_dataset()
    
    # Generate sample modeling code
    print("\n" + "="*60)
    print("SAMPLE MODELING CODE GENERATION")
    print("="*60)
    generate_sample_modeling_code()
    
    print(f"\nAnalysis completed!")
    print(f"Dataset ready for modeling with {df.shape[1]-2} features and {df.shape[0]:,} samples")
    print(f"Target variable is balanced with 30% positive cases")
    print(f"\\nNext steps:")
    print(f"1. Review feature correlations and engineering opportunities")
    print(f"2. Run the sample modeling code to build baseline models")
    print(f"3. Experiment with feature selection and hyperparameter tuning")
    print(f"4. Validate model performance with cross-validation")
