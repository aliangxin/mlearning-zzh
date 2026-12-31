
# 实验日志

## 0. 全局设置（全实验共用，改动需在此注明）

### 数据集

- 来源：织物缺陷数据集（archive/Dataset），9 类共 3067 张
- 类别：defect free 1666（正常）+ 8 类缺陷 1401（stain/hole/lines/horizontal/Broken stitch/Needle mark/Pinched fabric/Vertical）
- 主任务：正常 vs 缺陷 二分类（正类 = defect）；拓展任务：9 类细分类

### 数据划分（scripts/split_dataset.py 生成，全程共用，禁止重划分）

- 比例：train 1839 / val 614 / test 614（60/20/20，seed=42，分层抽样）
- 防泄漏：SHA-256 去重；processed/(1)/Copy 派生图与原图同组（group_id）；同组不跨划分
- test 集只允许在最终评估时使用一次，调参与选型仅用 train(CV) + val

### 预处理（E02 阶段固定）

- 灰度化（防颜色捷径：彩色图几乎全为缺陷类）+ 统一缩放 224×224（LANCZOS）
- 缓存：data/processed/{train,val,test}.npz，行序与 data/splits/*.csv 严格对齐

### 特征（E03 阶段固定）

| 特征   | 参数                                                                                          | 维度 |
| ------ | --------------------------------------------------------------------------------------------- | ---- |
| HOG    | orientations=9, pixels_per_cell=16×16, cells_per_block=2×2, L2-Hys                          | 6084 |
| LBP    | P=8, R=1, uniform，4×4 分块直方图归一化                                                      | 160  |
| GLCM   | 量化 32 级，距离 [1,2,4]，角度 [0°,45°,90°,135°]，contrast/correlation/energy/homogeneity | 48   |
| FUSION | HOG+LBP+GLCM 原始拼接（标准化在 Pipeline 内）                                                 | 6292 |

### 评估协议

- 分类器前置 StandardScaler（Pipeline 内，仅在各折训练部分 fit，防泄漏）
- 交叉验证：5 折分层（StratifiedKFold，shuffle=True，seed=42）
- 指标：Accuracy、F1（正类=defect）、ROC-AUC；报告均值±标准差

### 环境

- Windows + Anaconda base：python 3.13，numpy 2.3.5，scikit-learn 1.7.2，scikit-image 0.25.2

---

## 1. 实验记录

| 编号 | 日期       | 目的               | 配置                                                                           | train 5折CV                                             | val 结果                                                                                   | 结论 / 下一步                                                  |
| ---- | ---------- | ------------------ | ------------------------------------------------------------------------------ | ------------------------------------------------------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| E01  | 2026-12-31 | 建立基线（不调参） | LBP + SVM(rbf, C=10, gamma=scale)，其余见全局设置                              | acc _0.9663_± _0.0070_；<br />f1 0.9672± 0.0078 | acc 0.9674；f1 0.965 ____；AUC ____；混淆矩阵 TN__ FP__ FN__ TP__ | 基线确立；下一步跑特征×模型矩阵                               |
| E02  | 2026-12-31 | 特征×模型对照     | 4特征(HOG/LBP/GLCM/FUSION) × 5模型(SVM/LR/KNN/RF/GNB)，均默认参数，同 CV 协议 | 20 组结果见 feature_model_matrix.csv；最佳组合 ____     | 未使用（留作调参后复核）                                                                   | 最佳组合=____；下一步对该组合调参（GridSearch，仅用 train CV） |
| E03  |            |                    |                                                                                |                                                         |                                                                                            |                                                                |
