from pathlib import Path

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# NSL-KDD column names
columns = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

# Resolve paths relative to this script so training works from any cwd.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Load data
train_df = pd.read_csv(DATA_DIR / "train.csv", names=columns)
test_df = pd.read_csv(DATA_DIR / "test.csv", names=columns)

# Convert labels to binary: normal vs attack
train_df["label"] = train_df["label"].apply(lambda x: "normal" if x == "normal" else "attack")
test_df["label"] = test_df["label"].apply(lambda x: "normal" if x == "normal" else "attack")

# Drop difficulty column
train_df = train_df.drop("difficulty", axis=1)
test_df = test_df.drop("difficulty", axis=1)

# Separate features and labels
X_train = train_df.drop("label", axis=1)
y_train = train_df["label"]

X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]

# One-hot encode categorical columns
X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

# Align test columns to training columns
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model and columns
MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODELS_DIR / "intrusion_model.pkl")
joblib.dump(list(X_train.columns), MODELS_DIR / "model_columns.pkl")

print("\nModel saved to models/intrusion_model.pkl")
print("Feature columns saved to models/model_columns.pkl")
