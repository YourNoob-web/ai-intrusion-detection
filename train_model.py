from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
)

COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def load_dataset(csv_path):
    dataset = pd.read_csv(csv_path, names=COLUMNS)
    dataset["label"] = dataset["label"].apply(
        lambda value: "normal" if value == "normal" else "attack"
    )
    return dataset.drop(columns="difficulty")


def prepare_features(train_df, test_df):
    x_train = pd.get_dummies(train_df.drop(columns="label"))
    x_test = pd.get_dummies(test_df.drop(columns="label"))
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)

    y_train = train_df["label"]
    y_test = test_df["label"]
    return x_train, x_test, y_train, y_test


def save_confusion_matrix(y_true, y_pred, output_path):
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=["attack", "normal"],
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title("NSL-KDD Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(output_path, dpi=200)
    plt.close(display.figure_)


def main():
    train_df = load_dataset(DATA_DIR / "train.csv")
    test_df = load_dataset(DATA_DIR / "test.csv")
    x_train, x_test, y_train, y_test = prepare_features(train_df, test_df)

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    attack_recall = recall_score(y_test, y_pred, pos_label="attack")
    matrix = confusion_matrix(y_test, y_pred, labels=["attack", "normal"])

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Attack Recall: {attack_recall:.6f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", matrix)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "intrusion_model.pkl")
    joblib.dump(list(x_train.columns), MODELS_DIR / "model_columns.pkl")
    save_confusion_matrix(y_test, y_pred, RESULTS_DIR / "confusion_matrix.png")

    print("\nModel saved to models/intrusion_model.pkl")
    print("Feature columns saved to models/model_columns.pkl")
    print("Confusion matrix image saved to results/confusion_matrix.png")


if __name__ == "__main__":
    main()
