import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import extract_audio_features, is_valid_features


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    x_list = []
    y_list = []
    valid_idx = []

    for i, row in df.iterrows():
        try:
            feat = extract_audio_features(row["file_path"])
            if is_valid_features(feat):
                x_list.append(feat)
                y_list.append(row["label"])
                valid_idx.append(i)
        except Exception as e:
            print(f"Error on {row['file_path']}: {e}")

    if not x_list:
        raise RuntimeError("No valid audio features could be extracted.")

    x = np.vstack(x_list)
    y = np.array(y_list)
    return x, y, valid_idx


def train_models(
    metadata_path: str = "/content/clean_audio/metadata.csv",
    save_dir: str = "/content/drive/MyDrive/Deepfake_Detector/audio",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    df = pd.read_csv(metadata_path)
    print("Loaded rows:", len(df))

    x, y, valid_idx = build_feature_matrix(df)
    print("Features shape:", x.shape)

    indices = np.arange(len(y))
    x_train, x_test, y_train, y_test, train_idx, test_idx = train_test_split(
        x,
        y,
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)),
    ])
    rf_pipe.fit(x_train, y_train)
    y_pred_rf = rf_pipe.predict(x_test)
    print("=== Random Forest Results ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred_rf), 4))
    print("F1 Score:", round(f1_score(y_test, y_pred_rf), 4))

    hgb_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(max_iter=300, random_state=random_state)),
    ])
    hgb_pipe.fit(x_train, y_train)
    y_pred_hgb = hgb_pipe.predict(x_test)
    print("\n=== HistGradientBoosting Results ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred_hgb), 4))
    print("F1 Score:", round(f1_score(y_test, y_pred_hgb), 4))

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "hgb_audio_deepfake_model.joblib")
    joblib.dump(hgb_pipe, model_path)
    print("\nSaved best model to:", model_path)

    eval_bundle_path = os.path.join(save_dir, "hgb_eval_bundle.joblib")
    joblib.dump(
        {
            "x_test": x_test,
            "y_test": y_test,
            "y_pred_hgb": y_pred_hgb,
            "valid_idx": valid_idx,
            "test_idx": test_idx,
            "metadata_path": metadata_path,
        },
        eval_bundle_path,
    )
    print("Saved evaluation bundle to:", eval_bundle_path)

    return {
        "hgb_pipe": hgb_pipe,
        "x_test": x_test,
        "y_test": y_test,
        "y_pred_hgb": y_pred_hgb,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train audio deepfake detection models.")
    parser.add_argument("--metadata-path", default="/content/clean_audio/metadata.csv")
    parser.add_argument("--save-dir", default="/content/drive/MyDrive/Deepfake_Detector/audio")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train_models(
        metadata_path=args.metadata_path,
        save_dir=args.save_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )