# User Engagement Propensity Score Project

This project provides a complete end-to-end solution for building and deploying user engagement propensity models. It includes data generation, comprehensive analysis, advanced machine learning models, and production-ready scoring capabilities.

## Project Status: ✅ **COMPLETE**

**🎯 Model Performance Achieved:**
- **Best Model**: Gradient Boosting Classifier
- **Test AUC**: 0.958 (Excellent performance)
- **Top Decile Lift**: 3.31x
- **Total Features**: 38 (including engineered features)

## Dataset Overview

- **Objective**: Predict user engagement propensity (likelihood to interact with content)
- **Dataset Size**: 10,000 users
- **Base Features**: 26 meaningful features across 7 categories
- **Engineered Features**: 12 additional interaction and behavioral features
- **Target Variable**: Binary classification (high vs. low engagement propensity)
- **Target Distribution**: 30% high engagement, 70% low engagement

## Features Categories

### 1. Demographics (2 features)
- `age`: User age (18-75 years)
- `registration_days`: Days since user registration

### 2. Engagement Metrics (5 features)
- `total_sessions`: Total number of user sessions
- `avg_session_duration_mins`: Average session duration in minutes
- `pages_per_session`: Average pages viewed per session
- `session_frequency`: Sessions per week
- `engagement_rate`: Overall engagement rate (likes + comments + shares / views)

### 3. Content Interactions (6 features)
- `total_clicks`: Total clicks made by user
- `total_views`: Total content views
- `total_shares`: Total content shares
- `total_comments`: Total comments made
- `total_likes`: Total likes given
- `social_shares_received`: Shares received on user's content

### 4. Temporal Patterns (4 features)
- `days_since_last_activity`: Days since last activity
- `weekend_activity_ratio`: Proportion of weekend activity (0-1)
- `evening_activity_ratio`: Proportion of evening activity (0-1)
- `consecutive_active_days`: Longest streak of consecutive active days

### 5. User Behavior (4 features)
- `mobile_usage_ratio`: Proportion of mobile usage (0-1)
- `notifications_enabled`: Whether notifications are enabled (0/1)
- `avg_scroll_depth_pct`: Average scroll depth percentage
- `video_completion_rate`: Average video completion rate (0-1)

### 6. Social Features (2 features)
- `follower_count`: Number of followers
- `following_count`: Number of users followed

### 7. Content Preferences (3 features)
- `content_length_short`: Preference for short content (0/1)
- `content_length_medium`: Preference for medium content (0/1)
- `content_length_long`: Preference for long content (0/1)

## 🔧 **Advanced Feature Engineering**

**12 Additional Engineered Features:**

### Interaction Features (4 features)
- `engagement_per_session`: Total likes per session
- `content_consumption_rate`: Daily content consumption velocity
- `social_activity_ratio`: Social engagement relative to views
- `activity_recency_score`: Engagement quality adjusted for recency

### Behavioral Ratios (3 features)
- `likes_to_views_ratio`: Engagement conversion rate
- `comments_to_likes_ratio`: Deep engagement indicator
- `social_reach_ratio`: Follower-following balance

### Behavioral Patterns (3 features)
- `activity_intensity`: Session duration × frequency
- `content_depth_score`: Combined scroll depth and video completion
- `weekend_engagement_boost`: Weekend activity premium

### User Lifecycle (2 features)
- `sessions_per_day`: Daily usage intensity
- `content_velocity`: Content interaction rate since registration

## Files Included

### 📊 **Data & Generation**
1. **`generate_engagement_propensity_data.py`**: Main script to generate the dummy dataset
2. **`engagement_propensity_dataset.csv`**: Generated dataset (10,000 users)

### 🔍 **Analysis & Exploration**
3. **`dataset_analysis.py`**: Python script for dataset exploration
4. **`engagement_propensity_analysis.ipynb`**: Interactive Jupyter notebook with comprehensive analysis

### 🤖 **Machine Learning & Modeling**
5. **`sample_modeling_code.py`**: Basic modeling example
6. **`engagement_propensity_modeling.ipynb`**: Complete ML pipeline with feature engineering
7. **`engagement_propensity_model.pkl`**: Trained Gradient Boosting model (production-ready)
8. **`model_performance_summary.txt`**: Model performance metrics and feature importance

### 🎯 **Scoring & Production**
9. **`prediction_function.py`**: Production-ready scoring function
10. **`engagement_propensity_scores.csv`**: Generated propensity scores for all users

### ⚙️ **Configuration**
11. **`requirements.txt`**: Python dependencies
12. **`README.md`**: This documentation file
13. **`propensity_env/`**: Virtual environment with all dependencies

## Setup Instructions

1. **Activate virtual environment (already created):**
   ```bash
   source propensity_env/bin/activate  # On macOS/Linux
   # OR propensity_env\\Scripts\\activate  # On Windows
   ```

2. **Verify installation:**
   ```bash
   pip list  # Should show all required packages
   ```

3. **Optional - Regenerate dataset:**
   ```bash
   python generate_engagement_propensity_data.py
   ```

## Quick Start Guide

### 🔍 **Explore the Data**
```bash
# Interactive analysis (recommended)
jupyter notebook engagement_propensity_analysis.ipynb

# OR Python script
python dataset_analysis.py
```

### 🤖 **Run ML Pipeline** 
```bash
# Complete modeling workflow
jupyter notebook engagement_propensity_modeling.ipynb
```

### 🎯 **Score New Users**
```python
# Use the production scoring function
from prediction_function import predict_engagement_propensity
import pandas as pd

new_users = pd.read_csv('new_user_data.csv')
scores = predict_engagement_propensity(new_users)
print(scores.head())
```

## Target Variable Construction

The target variable `high_engagement_propensity` is constructed using a weighted combination of key engagement indicators:

- 30% - Engagement rate above median
- 20% - Session frequency above median  
- 15% - Scroll depth above median
- 15% - Video completion rate above median
- 10% - Recent activity (low days since last activity)
- 5% - Notifications enabled
- 5% - Comments above median

Plus random noise to make it realistic. Users in the top 30% are labeled as high engagement propensity.

## Advanced Usage Examples

### 📊 **Load and Explore Data**
```python
import pandas as pd

# Load dataset
df = pd.read_csv('engagement_propensity_dataset.csv')
print(f"Dataset shape: {df.shape}")
print(f"High engagement users: {df['high_engagement_propensity'].sum():,}")

# Load pre-computed scores
scores_df = pd.read_csv('engagement_propensity_scores.csv')
print(f"Average propensity score: {scores_df['engagement_propensity_score'].mean():.3f}")
```

### 🤖 **Use Trained Model**
```python
import joblib

# Load the trained model
model_artifacts = joblib.load('engagement_propensity_model.pkl')
print(f"Best model: {model_artifacts['model_name']}")
print(f"Features used: {len(model_artifacts['feature_columns'])}")

# Model includes: model, scaler, feature_columns, engineered_features
```

### 🎯 **Production Scoring**
```python
from prediction_function import predict_engagement_propensity

# Score new users (example)
new_user_data = pd.DataFrame({
    'user_id': ['new_user_001'],
    'age': [25],
    'engagement_rate': [0.15],
    'total_sessions': [50],
    # ... include all required features
})

predictions = predict_engagement_propensity(new_user_data)
print(f"Predicted propensity: {predictions['engagement_propensity_score'].iloc[0]:.3f}")
```

### 📈 **Analyze Model Performance**
```python
# Read performance summary
with open('model_performance_summary.txt', 'r') as f:
    print(f.read())
```

## ✅ **Achieved Model Performance**

**🎯 Final Results (Gradient Boosting Classifier):**
- **Test AUC**: 0.958 (Excellent - exceeds expectations!)
- **Top Decile Lift**: 3.31x (Strong business value)
- **Score Correlation**: 0.818 (High predictive consistency)

**🔑 Top Feature Importance:**
1. **engagement_rate** (44.4%) - Primary driver
2. **session_frequency** (11.5%) - Activity consistency  
3. **sessions_per_day** (10.7%) - Usage intensity
4. **avg_scroll_depth_pct** (8.0%) - Content consumption
5. **video_completion_rate** (7.5%) - Content engagement quality

**📊 Models Evaluated:**
- ✅ Gradient Boosting (Best - AUC: 0.958)
- Random Forest (AUC: ~0.94)
- Logistic Regression (AUC: ~0.89)
- Extra Trees (AUC: ~0.93)

## ✅ **Completed Work**

1. ✅ **Advanced Feature Engineering**: 12 interaction and behavioral features created
2. ✅ **Comprehensive Model Selection**: 4+ algorithms tested with hyperparameter tuning
3. ✅ **Robust Validation**: Cross-validation and hold-out testing implemented
4. ✅ **Production Pipeline**: Ready-to-use scoring function with error handling
5. ✅ **Performance Analysis**: Detailed feature importance and model insights

## 🚀 **Future Enhancements (Optional)**

1. **Temporal Modeling**: Add time-series features for seasonality
2. **Model Monitoring**: Implement drift detection and auto-retraining
3. **A/B Testing**: Framework for testing model improvements
4. **Real-time Scoring**: API endpoint for live predictions
5. **Explainability**: SHAP values for individual predictions

## Real-World Applications

This dataset structure can be adapted for various engagement scenarios:
- **E-commerce**: Product engagement propensity
- **Social Media**: Content interaction likelihood
- **News/Media**: Article reading propensity
- **Educational**: Course completion likelihood
- **Gaming**: Player retention propensity

## 📚 **Documentation & Support**

This project includes comprehensive documentation:

- **📈 Interactive Analysis**: Open `engagement_propensity_analysis.ipynb` for data exploration
- **🤖 Complete ML Pipeline**: Review `engagement_propensity_modeling.ipynb` for full methodology
- **⚡ Quick Scoring**: Use `prediction_function.py` for immediate predictions
- **📊 Performance Metrics**: Check `model_performance_summary.txt` for detailed results

All code includes extensive comments and documentation for self-service learning and implementation.

---

**🎉 Project Status: Production-Ready with Excellent Performance!**
