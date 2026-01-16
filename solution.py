
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# 1. Load Data
DATA_PATH = "data/load_data.csv"
df = pd.read_csv(DATA_PATH)

# 2. Clean Column Names 
df.columns = (
    df.columns
    .str.strip()
    .str.replace("\n", "", regex=False)
    .str.replace(".", "_", regex=False)
)

print("Cleaned Columns:")
print(df.columns.tolist())

# 3. Parse Date_Time (mixed format fix)
if 'Date_Time' not in df.columns:
    raise KeyError("Column 'Date_Time' not found")

df['Date_Time'] = pd.to_datetime(
    df['Date_Time'],
    dayfirst=True,      
    errors='coerce'     # converts bad rows to NaT
)

# Drop rows where datetime could not be parsed
df = df.dropna(subset=['Date_Time'])

# Sort chronologically
df = df.sort_values('Date_Time').reset_index(drop=True)

# 4. Feature Engineering
df['Hour'] = df['Date_Time'].dt.hour
df['Day'] = df['Date_Time'].dt.day
df['Month'] = df['Date_Time'].dt.month

df.drop(columns=['Date_Time'], inplace=True)

# 5. Encode Target
if 'Load_Type' not in df.columns:
    raise KeyError("Target column 'Load_Type' not found")

label_encoder = LabelEncoder()
df['Load_Type'] = label_encoder.fit_transform(df['Load_Type'])

print("\nLabel Mapping:")
for i, label in enumerate(label_encoder.classes_):
    print(f"{label} -> {i}")

# 6. Time-Based Train-Test Split (80/20)
split_idx = int(len(df) * 0.8)

train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

X_train = train_df.drop('Load_Type', axis=1)
y_train = train_df['Load_Type']

X_test = test_df.drop('Load_Type', axis=1)
y_test = test_df['Load_Type']

# 7. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 8. Model Training
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

model.fit(X_train_scaled, y_train)

# 9. Evaluation
y_pred = model.predict(X_test_scaled)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_
))

# 10. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# 11. Feature Importance
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=feature_importance,
    x='Importance',
    y='Feature'
)
plt.title("Feature Importance")
plt.tight_layout()
plt.show()

print("\nPipeline executed successfully.")
