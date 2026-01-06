import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import matplotlib.pyplot as plt

# ----------------------------
# Load dataset
# ----------------------------
DATA_PATH = os.path.join("data", "credit_risk_dataset.csv")
df = pd.read_csv(DATA_PATH)

df = df.drop_duplicates()
df = df.dropna(how="all")

# ----------------------------
# Helper: match feature columns by keyword
# ----------------------------
def first_match(keyword):
    for c in df.columns:
        if keyword.lower() in c.lower():
            return c
    raise Exception(f"Column not found containing '{keyword}'")

inc_col = first_match("income")
loan_col = first_match("loan")
int_col = first_match("int")
emp_col = first_match("emp")
cred_col = first_match("cred")

# ----------------------------
# Select feature set (copy, avoid view problems)
# ----------------------------
X = df[[inc_col, loan_col, int_col, emp_col, cred_col]].copy()

# ----------------------------
# Convert columns robustly (by positional reference)
# ----------------------------
encoders = {}

for i in range(X.shape[1]):

    col_data = X.iloc[:, i]

    # Case 1: already numeric → continue
    if pd.api.types.is_numeric_dtype(col_data):
        continue

    # Case 2: try numeric coercion
    converted = pd.to_numeric(col_data, errors="coerce")

    # If ANY numeric values appear, use that converted vector
    if converted.notna().sum() > 0:
        X.iloc[:, i] = converted
        continue

    # Case 3: fully categorical text → label encode 1-D array
    le = LabelEncoder()
    X.iloc[:, i] = le.fit_transform(col_data.astype(str))
    encoders[i] = le

# Drop rows that still contain NaN
X = X.dropna()

# ----------------------------
# Target (aligned with cleaned X indices)
# ----------------------------
target_candidates = [c for c in df.columns if "default" in c.lower() or "status" in c.lower()]
TARGET = target_candidates[0]

y = df.loc[X.index, TARGET]

# ----------------------------
# Scale always 5 features
# ----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X.values)

# ----------------------------
# Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# Train model
# ----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# ----------------------------
# Evaluate
# ----------------------------
pred = model.predict(X_test)
print("ACCURACY:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# ----------------------------
# Save model & scaler
# ----------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/risklens_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# ----------------------------
# Dashboard plots
# ----------------------------
os.makedirs("static", exist_ok=True)

# class distribution
plt.figure()
y.value_counts().plot(kind="bar")
plt.title("Class Distribution")
plt.tight_layout()
plt.savefig("static/class_distribution.png")
plt.close()

# feature importance
plt.figure()
imps = model.feature_importances_
plt.bar(range(len(imps)), imps)
plt.xticks(range(len(imps)), ["Income", "Loan Amt", "Interest", "Emp Len", "Cred Len"], rotation=45)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("static/feature_importance.png")
plt.close()

print("\nSUCCESS — Training completed and charts saved. Model now expects EXACTLY 5 inputs.")
