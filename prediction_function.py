
import joblib
import pandas as pd
import numpy as np

def predict_engagement_propensity(user_data):
    """
    Predict engagement propensity for new users

    Args:
        user_data: DataFrame with user features

    Returns:
        DataFrame with user_id and engagement_propensity_score
    """
    # Load the trained model
    model_artifacts = joblib.load('engagement_propensity_model.pkl')

    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    feature_columns = model_artifacts['feature_columns']
    model_name = model_artifacts['model_name']
    engineered_features = model_artifacts['engineered_features']

    # Apply feature engineering (same as training)
    X = user_data.copy()

    # Interaction features
    X['engagement_per_session'] = X['total_likes'] / np.maximum(X['total_sessions'], 1)
    X['content_consumption_rate'] = X['total_views'] / np.maximum(X['registration_days'], 1)
    X['social_activity_ratio'] = (X['total_shares'] + X['total_comments']) / np.maximum(X['total_views'], 1)
    X['activity_recency_score'] = X['engagement_rate'] / np.maximum(X['days_since_last_activity'], 1)

    # Ratio features
    X['likes_to_views_ratio'] = X['total_likes'] / np.maximum(X['total_views'], 1)
    X['comments_to_likes_ratio'] = X['total_comments'] / np.maximum(X['total_likes'], 1)
    X['social_reach_ratio'] = X['follower_count'] / np.maximum(X['following_count'], 1)

    # Behavioral patterns
    X['activity_intensity'] = X['total_sessions'] * X['avg_session_duration_mins']
    X['content_depth_score'] = X['avg_scroll_depth_pct'] * X['video_completion_rate'] / 100
    X['weekend_engagement_boost'] = X['weekend_activity_ratio'] * X['engagement_rate']

    # User lifecycle features
    X['sessions_per_day'] = X['total_sessions'] / np.maximum(X['registration_days'], 1)
    X['content_velocity'] = (X['total_clicks'] + X['total_views']) / np.maximum(X['registration_days'], 1)

    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    # Select features used in training
    X_model = X[feature_columns]

    # Apply scaling if needed
    if model_name in ['Logistic Regression', 'SVM']:
        X_scaled = scaler.transform(X_model)
        scores = model.predict_proba(X_scaled)[:, 1]
    else:
        scores = model.predict_proba(X_model)[:, 1]

    # Return results
    results = pd.DataFrame({
        'user_id': user_data['user_id'],
        'engagement_propensity_score': scores
    })

    return results

# Example usage:
# new_users = pd.read_csv('new_user_data.csv')
# predictions = predict_engagement_propensity(new_users)
# print(predictions.head())
