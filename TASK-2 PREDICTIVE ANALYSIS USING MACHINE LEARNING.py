# Language: Python
# This notebook demonstrates feature selection, model training,and evaluation using an external dataset (CSV or Excel)

# Necessary
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


# Step 1: Load dataset
# Replace 'your_dataset.csv' with the path to your CSV file
# Make sure 'target' column exists in your dataset
data = pd.read_csv('your_dataset.csv')

# Separate features and target
X = data.drop('target', axis=1)  # change 'target' to your actual target column name
y = data['target']
print(f"Dataset shape: {data.shape}")
print(data.head())


# Step 2: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 3: Feature scaling

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Step 4: Feature selection

selector = SelectKBest(score_func=f_classif, k=10)  # select top 10 features,if you want you can adjust the k value for top selections
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

# Get selected feature names
selected_feature_indices = selector.get_support(indices=True)
selected_features = X.columns[selected_feature_indices]
print("Selected Features:", selected_features.tolist())


# Step 5: Model training

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_selected, y_train)


# Step 6: Predictions and evaluation

y_pred = model.predict(X_test_selected)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

print("Classification Report:")
print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# Step 7: This is an Optional code for checking

cv_scores = cross_val_score(model, X_train_selected, y_train, cv=5)
print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean():.4f}")
