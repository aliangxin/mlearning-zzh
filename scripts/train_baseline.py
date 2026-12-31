"""Train a baseline fabric-defect classifier on the split CSV files.

Examples:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --features glcm lbp hog --classifier logreg --output outputs/glcm_lbp_hog_logreg
    python scripts/train_baseline.py --classifier svm --evaluate-test --output outputs/baseline
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import gabor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

LABELS = ("normal", "defect")


def read_gray(path: Path) -> np.ndarray:
    """Read an image as 8-bit grayscale; this handles RGB, L and LA files."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def preprocess_image(gray: np.ndarray, size: int, enhancement: str) -> np.ndarray:
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    if enhancement == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    elif enhancement == "illum":
        image = gray.astype(np.float32)
        background = cv2.GaussianBlur(image, (0, 0), sigmaX=25)
        gray = np.clip(image / (background + 1e-3) * 128.0, 0, 255).astype(np.uint8)
    return gray


def glcm_features(gray: np.ndarray, levels: int = 32) -> np.ndarray:
    quantized = (gray.astype(np.float32) * levels / 256.0).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)
    matrix = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=levels,
        symmetric=True,
        normed=True,
    )
    props = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        parts = [np.asarray(graycoprops(matrix, prop)).ravel() for prop in props]
    return np.nan_to_num(np.concatenate(parts), nan=0.0, posinf=0.0, neginf=0.0)


def lbp_features(gray: np.ndarray, points: int = 8, radius: float = 1.0) -> np.ndarray:
    codes = local_binary_pattern(gray, points, radius, method="uniform")
    hist = np.bincount(codes.astype(np.int64).ravel(), minlength=points + 2).astype(
        np.float64
    )
    total = hist.sum()
    return hist / total if total > 0 else hist


def hog_features(gray: np.ndarray) -> np.ndarray:
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )


def gabor_features(
    gray: np.ndarray,
    frequencies: tuple[float, ...] = (0.1, 0.2, 0.3),
    angles: tuple[float, ...] = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
) -> np.ndarray:
    image = gray.astype(np.float32) / 255.0
    parts: list[float] = []
    for frequency in frequencies:
        for angle in angles:
            real, imag = gabor(image, frequency=frequency, theta=angle)
            magnitude = np.hypot(real, imag)
            parts.extend([float(magnitude.mean()), float(magnitude.std())])
    return np.asarray(parts, dtype=np.float64)


FEATURES = {
    "glcm": glcm_features,
    "lbp": lbp_features,
    "hog": hog_features,
    "gabor": gabor_features,
}


def extract_features(gray: np.ndarray, names: list[str]) -> np.ndarray:
    return np.hstack([FEATURES[name](gray) for name in names])


def load_manifest(path: Path, data_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = {"relative_path", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame[["relative_path", "label"]].isna().any().any():
        raise ValueError(f"{path} contains empty relative_path or label")
    invalid = set(frame["label"]) - set(LABELS)
    if invalid:
        raise ValueError(f"{path} has invalid labels: {sorted(invalid)}")
    missing_files = [
        value for value in frame["relative_path"] if not (data_dir / value).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} images are missing, e.g. {missing_files[0]}"
        )
    return frame


def build_features(
    frame: pd.DataFrame,
    data_dir: Path,
    feature_names: list[str],
    image_size: int,
    enhancement: str,
) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    for index, relative_path in enumerate(frame["relative_path"], start=1):
        gray = read_gray(data_dir / relative_path)
        gray = preprocess_image(gray, image_size, enhancement)
        rows.append(extract_features(gray, feature_names))
        if index % 500 == 0:
            print(f"  processed {index}/{len(frame)} images")
    if not rows:
        raise ValueError("No images to process")
    return np.vstack(rows), frame["label"].to_numpy()


def build_model(name: str, seed: int):
    imputer = SimpleImputer(strategy="median")
    if name == "svm":
        return make_pipeline(
            imputer,
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=seed),
        )
    if name == "logreg":
        return make_pipeline(
            imputer,
            StandardScaler(),
            LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=seed
            ),
        )
    if name == "knn":
        return make_pipeline(
            imputer, StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        )
    if name == "rf":
        return make_pipeline(
            imputer,
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        )
    raise ValueError(f"Unknown classifier: {name}")


def defect_scores(model, features: np.ndarray) -> np.ndarray:
    classes = list(model.classes_)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return probabilities[:, classes.index("defect")]
    scores = model.decision_function(features)
    # Binary SVC decision_function is positive for classes_[1]. With string
    # labels sorted alphabetically, "defect" is classes_[0], so flip the sign.
    if classes.index("defect") == 0:
        return -scores
    return scores


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    binary = (y_true == "defect").astype(int)
    precision, recall, thresholds = precision_recall_curve(binary, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    if len(thresholds) == 0:
        return 0.0
    return float(thresholds[int(np.argmax(f1[:-1]))])


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    binary = (y_true == "defect").astype(int)
    predicted = np.where(scores >= threshold, "defect", "normal")
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(
            precision_score(y_true, predicted, pos_label="defect", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predicted, pos_label="defect", zero_division=0)
        ),
        "f1": float(f1_score(y_true, predicted, pos_label="defect", zero_division=0)),
        "roc_auc": float(roc_auc_score(binary, scores)),
        "pr_auc": float(average_precision_score(binary, scores)),
        "confusion_matrix": confusion_matrix(
            y_true, predicted, labels=list(LABELS)
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/Dataset"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--features",
        nargs="+",
        choices=list(FEATURES),
        default=["glcm", "lbp"],
    )
    parser.add_argument(
        "--classifier",
        choices=["svm", "logreg", "rf", "knn"],
        default="svm",
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument(
        "--enhancement", choices=["none", "clahe", "illum"], default="none"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Also evaluate the final model on test.csv. Use only once for the final report.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    splits_dir = args.splits_dir.resolve()
    print("Loading manifests and extracting features...")
    train_frame = load_manifest(splits_dir / "train.csv", data_dir)
    val_frame = load_manifest(splits_dir / "val.csv", data_dir)
    started = time.perf_counter()
    train_x, train_y = build_features(
        train_frame, data_dir, args.features, args.image_size, args.enhancement
    )
    val_x, val_y = build_features(
        val_frame, data_dir, args.features, args.image_size, args.enhancement
    )
    feature_seconds = time.perf_counter() - started

    model = build_model(args.classifier, args.seed)
    fit_started = time.perf_counter()
    model.fit(train_x, train_y)
    fit_seconds = time.perf_counter() - fit_started

    val_scores = defect_scores(model, val_x)
    threshold = choose_threshold(val_y, val_scores)
    metrics = {
        "config": {
            "features": args.features,
            "classifier": args.classifier,
            "image_size": args.image_size,
            "enhancement": args.enhancement,
            "threshold": threshold,
            "seed": args.seed,
        },
        "train_size": len(train_y),
        "val_size": len(val_y),
        "feature_dim": int(train_x.shape[1]),
        "feature_seconds": feature_seconds,
        "fit_seconds": fit_seconds,
        "validation": compute_metrics(val_y, val_scores, threshold),
    }

    if args.evaluate_test:
        test_frame = load_manifest(splits_dir / "test.csv", data_dir)
        test_x, test_y = build_features(
            test_frame, data_dir, args.features, args.image_size, args.enhancement
        )
        test_scores = defect_scores(model, test_x)
        metrics["test"] = compute_metrics(test_y, test_scores, threshold)

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": args.features,
            "image_size": args.image_size,
            "enhancement": args.enhancement,
            "threshold": threshold,
            "seed": args.seed,
        },
        output_dir / "model.joblib",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved model and metrics to: {output_dir}")


if __name__ == "__main__":
    main()
