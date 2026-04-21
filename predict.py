from pathlib import Path

import joblib
import pandas as pd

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


def load_test_data(csv_path):
    return pd.read_csv(csv_path, names=COLUMNS)


def prepare_features(dataset, model_columns):
    actual_labels = dataset["label"].apply(
        lambda value: "normal" if value == "normal" else "attack"
    )
    features = dataset.drop(columns=["label", "difficulty"])
    features = pd.get_dummies(features)
    features = features.reindex(columns=model_columns, fill_value=0)
    return actual_labels, features


def build_preview(actual_labels, predicted_labels, rows=20):
    preview = pd.DataFrame(
        {
            "Actual": actual_labels,
            "Predicted": predicted_labels,
        }
    )
    preview["Match"] = preview["Actual"] == preview["Predicted"]
    preview["Match"] = preview["Match"].map({True: "Yes", False: "No"})
    return preview.head(rows).rename_axis("Row").reset_index()


def main():
    model = joblib.load(MODELS_DIR / "intrusion_model.pkl")
    model_columns = joblib.load(MODELS_DIR / "model_columns.pkl")

    test_df = load_test_data(DATA_DIR / "test.csv")
    actual_labels, features = prepare_features(test_df, model_columns)
    predictions = model.predict(features)
    preview = build_preview(actual_labels, predictions)

    print("Prediction preview for data/test.csv:\n")
    print(preview.to_string(index=False))
    print(f"\nRecords scored: {len(predictions)}")
    print("Use train_model.py to view full metrics and the confusion matrix image.")


if __name__ == "__main__":
    main()
