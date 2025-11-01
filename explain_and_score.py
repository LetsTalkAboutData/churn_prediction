import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

print("Loading churn model and data...")

# Load the trained churn model pipeline
pipeline = joblib.load('churn_model_pipeline.joblib')
df = pd.read_csv('churn_data.csv')

# Features and target
X = df.drop(columns=['customer_id', 'churned'], axis=1)
y = df['churned']

# train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Explainability with SHAP
print("Calculating SHAP values for model explainability...")
model = pipeline.named_steps['model']
preprocessor = pipeline.named_steps['preprocessor']

# Preprocess test data
feature_names = numeric_features = X.columns.tolist()
X_test_transformed = pd.DataFrame(preprocessor.transform(X_test), columns=feature_names)

# Use TreeExplainer for XGBoost
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_transformed)

# Summary plot
print("Generating SHAP summary plot...")
shap.summary_plot(shap_values, X_test_transformed, plot_type="bar", show=False)
plt.title("SHAP Summary Plot for Churn Model")
plt.savefig('shap_summary_plot.png', bbox_inches='tight')
print("SHAP summary plot saved as shap_summary_plot.png")

# Simulate Deployment Scoring
print("Simulating deployment scoring on new data...")
new_data = pd.DataFrame({
    'subscription_length_months': [12, 24],
    'support_tickets_count': [1, 5],
    'avg_order_value': [50.0, 150.0],
    'total_transactions': [10, 60],
    'months_since_last_active': [2, 8]
})

# Preprocess new data
new_data_transformed = pd.DataFrame(preprocessor.transform(new_data), columns=feature_names)

# Get model predictions
predictions = pipeline.predict(new_data_transformed)
prediction_probabilities = pipeline.predict_proba(new_data_transformed)[:, 1]
for i, (pred, prob) in enumerate(zip(predictions, prediction_probabilities)):
    print(f"Customer {i+1}: Churn Prediction = {pred}, Probability = {prob:.4f}")
print("Deployment scoring simulation complete.")