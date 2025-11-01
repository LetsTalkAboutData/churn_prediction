import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

print("Starting churn model training...")

df = pd.read_csv('churn_data.csv')

# Features and target
X = df.drop(columns=['customer_id', 'churned'], axis=1)
y = df['churned']

# Feature names for later use
feature_names = X.columns.tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, feature_names)
    ], remainder='passthrough'
)

# Complete pipeline with SMOTE and XGBoost
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('model', model)
])

# Train the model
pipeline.fit(X_train, y_train)

# Evaluate the model
y_pred = pipeline.predict(X_test)

# Classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ROC-AUC Score
y_proba = pipeline.predict_proba(X_test)[:, 1]
print("ROC-AUC Score:")
print(roc_auc_score(y_test, y_proba))

# Save the trained model
joblib.dump(pipeline, 'churn_model_pipeline.joblib')
print("Churn model training complete and model saved to churn_model_pipeline.joblib")

# Save test data + predictions for Power BI
test_results = X_test.copy()
test_results['actual_churn'] = y_test
test_results['predicted_churn'] = y_pred
test_results['predicted_proba'] = y_proba
test_results['customer_id'] = df.loc[X_test.index, 'customer_id'].values
test_results.to_csv('churn_model_test_results.csv', index=False)
print("Test results with predictions saved to churn_model_test_results.csv")