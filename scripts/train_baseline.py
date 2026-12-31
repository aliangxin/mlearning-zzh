r"""最基础的织物瑕疵二分类：GLCM + LBP 特征，SVM 分类器。

运行前确认当前目录是项目根目录（H:\\mlearning-zzh），然后执行：
    .\.venv\Scripts\python.exe scripts\train_basic.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_DIR = Path("data/raw/Dataset")
SPLIT_DIR = Path("data/splits")
OUTPUT_DIR = Path("outputs")
IMAGE_SIZE = (128, 128)

# 验证集结果满意后，再把这里改成 True，用测试集评估一次。
USE_TEST = False


def glcm_features(gray):
    """把灰度图量化后计算 GLCM 的 5 种纹理属性。"""
    levels = 32
    quantized = (gray.astype(np.float32) * levels / 256).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)
    matrix = graycomatrix(
        quantized,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=levels,
        symmetric=True,
        normed=True,
    )
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    parts = [graycoprops(matrix, prop).ravel() for prop in props]
    return np.nan_to_num(np.concatenate(parts), nan=0.0, posinf=0.0, neginf=0.0)


def lbp_features(gray):
    """计算均匀 LBP 的归一化直方图。"""
    lbp = local_binary_pattern(gray, P=8, R=1.0, method="uniform")
    histogram = np.bincount(lbp.astype(int).ravel(), minlength=10).astype(float)
    return histogram / histogram.sum()


def get_features(gray):
    """一张图的特征 = GLCM(20 维) + LBP(10 维)，共 30 维。"""
    return np.hstack([glcm_features(gray), lbp_features(gray)])


def load_split(split_name):
    """读取 train/val/test.csv，返回特征矩阵 X 和标签 y。"""
    table = pd.read_csv(SPLIT_DIR / f"{split_name}.csv")
    features = []
    for relative_path in table["relative_path"]:
        image_path = DATA_DIR / relative_path
        # 统一转成灰度并缩放到固定大小，兼容 RGB、L、LA 等不同模式。
        with Image.open(image_path) as image:
            image = image.convert("L").resize(IMAGE_SIZE)
            gray = np.array(image)
        features.append(get_features(gray))
    return np.array(features), table["label"].to_numpy()


def evaluate(model, scaler, split_name):
    """在指定划分上预测并打印指标。"""
    features, labels = load_split(split_name)
    scaled = scaler.transform(features)
    predicted = model.predict(scaled)

    print(f"\n===== {split_name} 集结果 =====")
    print(classification_report(labels, predicted, digits=4))
    print("混淆矩阵（行是真实标签，列是预测标签）：")
    print(confusion_matrix(labels, predicted, labels=["normal", "defect"]))


def main():
    print("正在读取训练集和验证集...")
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")

    # 先只用训练集计算均值和标准差，再分别变换训练集和验证集。
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)

    model = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=42)
    model.fit(x_train_scaled, y_train)

    val_pred = model.predict(x_val_scaled)
    print("\n===== val 集结果 =====")
    print(classification_report(y_val, val_pred, digits=4))
    print("混淆矩阵（行是真实标签，列是预测标签）：")
    print(confusion_matrix(y_val, val_pred, labels=["normal", "defect"]))

    # 保存模型和标准化器，方便后面做单图预测。
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "scaler": scaler},
        OUTPUT_DIR / "basic_model.joblib",
    )

    # 只有确定模型后，才把文件顶部的 USE_TEST 改成 True。
    if USE_TEST:
        evaluate(model, scaler, "test")


if __name__ == "__main__":
    main()
