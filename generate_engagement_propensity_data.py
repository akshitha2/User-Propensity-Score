"""
Dummy Data Generator for Engagement Propensity Scoring

This script generates a realistic dataset for predicting user engagement propensity
with approximately 20 features relevant to content interaction likelihood.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_engagement_propensity_data(n_users=10000):
    """
    Generate dummy data for engagement propensity scoring
    
    Args:
        n_users (int): Number of users to generate
    
    Returns:
        pd.DataFrame: Dataset with features and target variable
    """
    
    print(f"Generating dataset for {n_users} users...")
    
    # Initialize data dictionary
    data = {}
    
    # 1. User Demographics & Account Info
    data['user_id'] = [f'user_{i:06d}' for i in range(n_users)]
    data['age'] = np.random.normal(35, 12, n_users).astype(int)
    data['age'] = np.clip(data['age'], 18, 75)  # Realistic age range
    
    data['registration_days'] = np.random.exponential(365, n_users).astype(int)
    data['registration_days'] = np.clip(data['registration_days'], 1, 2000)
    
    # 2. Historical Engagement Metrics
    data['total_sessions'] = np.random.poisson(50, n_users)
    data['avg_session_duration_mins'] = np.random.gamma(2, 8, n_users)
    data['pages_per_session'] = np.random.gamma(1.5, 2, n_users)
    
    # 3. Content Interaction History
    data['total_clicks'] = np.random.poisson(100, n_users)
    data['total_views'] = data['total_clicks'] + np.random.poisson(50, n_users)
    data['total_shares'] = np.random.poisson(5, n_users)
    data['total_comments'] = np.random.poisson(8, n_users)
    data['total_likes'] = np.random.poisson(25, n_users)
    
    # 4. Temporal Engagement Patterns
    data['days_since_last_activity'] = np.random.exponential(7, n_users)
    data['weekend_activity_ratio'] = np.random.beta(2, 2, n_users)  # 0-1 ratio
    data['evening_activity_ratio'] = np.random.beta(1.5, 1.5, n_users)
    data['consecutive_active_days'] = np.random.poisson(5, n_users)
    
    # 5. Device & Platform Behavior
    data['mobile_usage_ratio'] = np.random.beta(3, 2, n_users)  # Higher mobile usage
    data['notifications_enabled'] = np.random.choice([0, 1], n_users, p=[0.3, 0.7])
    
    # 6. Content Preferences & Depth
    data['avg_scroll_depth_pct'] = np.random.beta(2, 3, n_users) * 100
    data['video_completion_rate'] = np.random.beta(1.5, 2, n_users)
    data['preferred_content_length'] = np.random.choice(['short', 'medium', 'long'], 
                                                       n_users, p=[0.4, 0.4, 0.2])
    
    # 7. Social Features
    data['follower_count'] = np.random.pareto(1, n_users) * 10
    data['following_count'] = np.random.pareto(1.2, n_users) * 15
    data['social_shares_received'] = np.random.poisson(3, n_users)
    
    # 8. Calculated Engagement Metrics
    data['engagement_rate'] = (data['total_likes'] + data['total_comments'] + data['total_shares']) / np.maximum(data['total_views'], 1)
    data['session_frequency'] = data['total_sessions'] / np.maximum(data['registration_days'], 1) * 7  # sessions per week
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Create categorical encoding for content length preference
    df['content_length_short'] = (df['preferred_content_length'] == 'short').astype(int)
    df['content_length_medium'] = (df['preferred_content_length'] == 'medium').astype(int)
    df['content_length_long'] = (df['preferred_content_length'] == 'long').astype(int)
    
    # Drop original categorical column
    df = df.drop('preferred_content_length', axis=1)
    
    # Apply realistic constraints and correlations
    df['avg_scroll_depth_pct'] = np.clip(df['avg_scroll_depth_pct'], 10, 100)
    df['video_completion_rate'] = np.clip(df['video_completion_rate'], 0.05, 0.95)
    df['engagement_rate'] = np.clip(df['engagement_rate'], 0, 1)
    df['session_frequency'] = np.clip(df['session_frequency'], 0, 50)
    df['follower_count'] = np.clip(df['follower_count'], 0, 10000)
    df['following_count'] = np.clip(df['following_count'], 0, 5000)
    
    # Create TARGET VARIABLE: High engagement propensity (binary)
    # This is based on a combination of features with some noise
    engagement_score = (
        0.3 * (df['engagement_rate'] > df['engagement_rate'].median()).astype(int) +
        0.2 * (df['session_frequency'] > df['session_frequency'].median()).astype(int) +
        0.15 * (df['avg_scroll_depth_pct'] > df['avg_scroll_depth_pct'].median()).astype(int) +
        0.15 * (df['video_completion_rate'] > df['video_completion_rate'].median()).astype(int) +
        0.1 * (df['days_since_last_activity'] < df['days_since_last_activity'].median()).astype(int) +
        0.05 * df['notifications_enabled'] +
        0.05 * (df['total_comments'] > df['total_comments'].median()).astype(int)
    )
    
    # Add some noise and convert to binary
    noise = np.random.normal(0, 0.1, n_users)
    engagement_score_with_noise = engagement_score + noise
    
    # Create binary target: top 30% are high engagement propensity
    threshold = np.percentile(engagement_score_with_noise, 70)
    df['high_engagement_propensity'] = (engagement_score_with_noise > threshold).astype(int)
    
    # Add a continuous propensity score as well
    df['engagement_propensity_score'] = (engagement_score_with_noise - engagement_score_with_noise.min()) / (engagement_score_with_noise.max() - engagement_score_with_noise.min())
    
    return df

def display_dataset_summary(df):
    """Display summary statistics of the generated dataset"""
    print("\n" + "="*60)
    print("ENGAGEMENT PROPENSITY DATASET SUMMARY")
    print("="*60)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"Number of features: {df.shape[1] - 2}")  # Excluding user_id and target
    print(f"Target variable distribution:")
    print(df['high_engagement_propensity'].value_counts())
    print(f"Target positive rate: {df['high_engagement_propensity'].mean():.2%}")
    
    print("\nFeature Overview:")
    print("-" * 40)
    
    # Group features by category
    demographic_features = ['age', 'registration_days']
    engagement_features = ['total_sessions', 'avg_session_duration_mins', 'pages_per_session', 
                          'session_frequency', 'engagement_rate']
    interaction_features = ['total_clicks', 'total_views', 'total_shares', 'total_comments', 
                           'total_likes', 'social_shares_received']
    temporal_features = ['days_since_last_activity', 'weekend_activity_ratio', 
                        'evening_activity_ratio', 'consecutive_active_days']
    behavior_features = ['mobile_usage_ratio', 'notifications_enabled', 'avg_scroll_depth_pct', 
                        'video_completion_rate']
    social_features = ['follower_count', 'following_count']
    content_features = ['content_length_short', 'content_length_medium', 'content_length_long']
    
    feature_groups = {
        'Demographic': demographic_features,
        'Engagement Metrics': engagement_features,
        'Content Interactions': interaction_features,
        'Temporal Patterns': temporal_features,
        'User Behavior': behavior_features,
        'Social Features': social_features,
        'Content Preferences': content_features
    }
    
    for group_name, features in feature_groups.items():
        print(f"\n{group_name}:")
        for feature in features:
            if feature in df.columns:
                print(f"  - {feature}")
    
    print(f"\nTotal Features: {sum(len(features) for features in feature_groups.values())}")
    
    print("\nSample Statistics:")
    print("-" * 40)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(df[numeric_cols].describe().round(2))

if __name__ == "__main__":
    # Generate the dataset
    df = generate_engagement_propensity_data(n_users=10000)
    
    # Display summary
    display_dataset_summary(df)
    
    # Save to CSV
    output_file = "/Users/akshithasaripalli/Desktop/User Propensity Score/engagement_propensity_dataset.csv"
    df.to_csv(output_file, index=False)
    print(f"\nDataset saved to: {output_file}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print("-" * 60)
    print(df.head())
    
    print("\nDataset generation completed successfully!")
