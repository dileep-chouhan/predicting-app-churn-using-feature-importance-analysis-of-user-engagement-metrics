import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.impute import SimpleImputer
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
# Generate synthetic user engagement data
num_users = 500
data = {
    'daily_sessions': np.random.randint(1, 5, size=num_users),
    'avg_session_duration': np.random.randint(5, 60, size=num_users),
    'features_used': np.random.randint(1, 10, size=num_users),
    'app_opens': np.random.randint(1, 10, size=num_users),
    'churn': np.random.choice([0, 1], size=num_users, p=[0.8, 0.2]) # 20% churn rate
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# Handle missing values (if any) -  Illustrative, our synthetic data has no missing values.
imputer = SimpleImputer(strategy='mean')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
# --- 3. Feature Importance Analysis and Model Building ---
X = df_imputed.drop('churn', axis=1)
y = df_imputed['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train a RandomForestClassifier (can be replaced with other models)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
# Feature Importance
feature_importances = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_})
feature_importances = feature_importances.sort_values(by='Importance', ascending=False)
# --- 4. Model Evaluation ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print("Model Accuracy:", accuracy)
print("Classification Report:\n", report)
# --- 5. Visualization ---
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importances)
plt.title('Feature Importance')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
# Save the plot to a file
output_filename = 'feature_importance.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.tight_layout()
output_filename2 = 'correlation_matrix.png'
plt.savefig(output_filename2)
print(f"Plot saved to {output_filename2}")