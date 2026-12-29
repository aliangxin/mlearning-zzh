"""项目共享常量。"""

LABELS: tuple[str, ...] = ("normal", "defect")
POSITIVE_LABEL = "defect"

SUPPORTED_FEATURES: tuple[str, ...] = ("glcm", "lbp", "hog")
SUPPORTED_CLASSIFIERS: tuple[str, ...] = ("svm", "logistic_regression", "random_forest", "knn")
SUPPORTED_ENHANCEMENTS: tuple[str, ...] = ("none", "clahe")
