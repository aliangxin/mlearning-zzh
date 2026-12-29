# 基于机器学习的工业表面缺陷 / 织物瑕疵检测

[![CI](https://github.com/aliangxin/mlearning-zzh/actions/workflows/ci.yml/badge.svg)](https://github.com/aliangxin/mlearning-zzh/actions/workflows/ci.yml)

本项目使用公开工业表面缺陷数据集，完成图像增强、纹理特征提取和二分类缺陷判别，
对比不同特征描述子与分类器组合，并分析光照、噪声对检测效果的影响。项目面向 AI 验布等
工业质检应用场景。

## 项目目标

- 使用公开工业表面缺陷 / 织物瑕疵数据集，建立可复现的训练、验证和测试划分。
- 完成图像增强与纹理特征提取，比较 GLCM、LBP、HOG、Gabor 等特征描述子。
- 构建正常 / 缺陷二分类模型，对比不同特征与分类器组合。
- 评估光照变化、噪声等退化条件对检测效果的影响。
- 整理可复现的实验结果，并提供 AI 验布场景的推理演示。

## 协作方式

- 两个人直接向 `main` 提交并推送即可，无需 PR 审批。
- 建议小步提交；较大的改动或并行实验可以临时开分支，完成后再合并。
- CI 在每次推送到 `main` 时自动运行 lint、测试和 CLI 冒烟测试，推送前本地跑一下测试即可。
- 原始数据、处理后数据和模型权重不提交；数据来源、许可证和固定划分写在 README 或最终报告中。
- 后续任务见 GitHub Issues（#3–#9），用标签和里程碑区分即可。

## 快速开始

推荐使用 [uv](https://docs.astral.sh/uv/) 管理 Python 和依赖。项目默认使用 Python 3.13，
完整依赖版本保存在 `uv.lock`。

```powershell
git clone https://github.com/aliangxin/mlearning-zzh.git
cd mlearning-zzh
uv sync --frozen --extra dev
uv run pytest -q
```

不使用 `uv` 时，也可以用普通虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

macOS / Linux 激活虚拟环境使用 `source .venv/bin/activate`。

可选安装 pre-commit 钩子（不安装也不影响，CI 仍会检查）：

```powershell
uv run pre-commit install
```

如果本机用户目录的 `.cache` 不可写，可以先设置 `$env:PRE_COMMIT_HOME = Join-Path $PWD ".pre-commit-cache"`。

## 先跑通演示基线

在真实数据集准备好之前，可以先生成一组带固定种子的合成纹理 / 瑕疵图像，完整跑通
“生成数据 → 训练 → 评估”流程：

```powershell
uv run fabric-defect make-demo-data
uv run fabric-defect train --config configs/demo.yaml --output outputs/demo
uv run fabric-defect evaluate --model outputs/demo/model.joblib --output outputs/demo/test_metrics.json
```

也可以使用 `uv run python -m fabric_defect ...` 调用同一个命令行入口。生成的
`data/raw/demo/` 和 `outputs/` 都被 `.gitignore` 忽略。

- `train` 只用训练集拟合，并在验证集上计算指标；不会读取测试集。
- `evaluate` 默认读取模型配置中的 `test_manifest`，用于最终测试集评估。
- 训练输出包括 `model.joblib`、`metrics.json`、`config.yaml`；测试评估结果另存为
  `test_metrics.json`。

## 使用真实数据

1. 下载并整理公开数据集，确定固定的 `train / val / test` 划分。
2. 在 `configs/baseline.yaml` 中修改数据路径和参数。
3. 运行基线和最终评估：

```powershell
uv run fabric-defect train --config configs/baseline.yaml --output outputs/baseline
uv run fabric-defect evaluate --model outputs/baseline/model.joblib --output outputs/baseline/test_metrics.json
```

数据清单是 UTF-8 CSV，至少包含 `relative_path`、`label`，推荐同时包含 `group_id`。
`relative_path` 相对配置中的 `image_dir`，`label` 只能是 `normal` 或 `defect`。

```csv
relative_path,label,group_id
sample_001.png,normal,fabric_A
sample_002.png,defect,fabric_B
```

同一原始样本或同一块面料产生的多张图，建议给相同的 `group_id`，划分时避免同一组同时进入
训练集和测试集。测试集只在模型确定后通过 `evaluate` 使用。

## 当前基线能力

- **预处理**：缩放到固定尺寸；可选 `clahe` 增强。新增增强方式请扩展
  `src/fabric_defect/features.py`。
- **特征**：`glcm`（20 维）、`lbp`（10 维）、`hog`（维数随图像尺寸变化），可在配置中
  任意组合；新增特征只需注册到 `FEATURE_EXTRACTORS`。
- **分类器**：`svm`、`logistic_regression`、`random_forest`、`knn`，统一经过
  `StandardScaler` 包装；随机种子统一来自配置顶层 `seed`。
- **输出指标**：Accuracy、Precision、Recall、F1、ROC-AUC（两个类别都存在时）以及混淆矩阵。
- **演示数据**：`make-demo-data` 生成合成图像和划分，仅用于流程验收和测试，不代表真实
  工业数据上的性能。

## 目录结构

```text
.
├─ .github/workflows/ci.yml    # CI：lint、格式、测试和 CLI 冒烟
├─ configs/                    # demo.yaml（合成演示）与 baseline.yaml（真实数据模板）
├─ src/fabric_defect/
│  ├─ cli.py                   # make-demo-data / train / evaluate 命令
│  ├─ config.py                # YAML 配置校验与序列化
│  ├─ data.py                  # manifest 解析、灰度图读写
│  ├─ features.py              # 预处理与 GLCM / LBP / HOG 特征
│  ├─ models.py                # 分类器工厂
│  ├─ evaluation.py            # 二分类指标
│  ├─ pipeline.py              # 训练、保存模型、独立评估
│  └─ synthetic.py             # 合成演示数据生成
├─ tests/                      # 配置、特征、分类器和 CLI 冒烟测试
├─ .editorconfig               # 编辑器缩进与换行约定
├─ .gitattributes              # Git 文本 / 二进制与换行约定
├─ .pre-commit-config.yaml     # 提交前自动 lint 与格式化
├─ Makefile                    # 常用命令（非 Windows 环境可选）
├─ pyproject.toml              # 依赖、包与工具配置
├─ uv.lock                     # 锁定的依赖版本
└─ .python-version             # 项目 Python 版本
```

## 常用命令

```powershell
uv run ruff check .                  # lint
uv run ruff format .                 # 格式化
uv run ruff format --check .         # 只检查格式
uv run pytest -q                     # 测试
uv run pre-commit run --all-files    # 手动运行提交前检查
```

安装了 `make` 的环境可以使用 `make sync`、`make check`、`make demo`。

修改依赖时编辑 `pyproject.toml`，运行 `uv lock` 和 `uv sync --extra dev`，然后把
`pyproject.toml` 与 `uv.lock` 一起提交。不要手工编辑 `uv.lock`。

## 当前状态

- [x] 初始化仓库、任务标签与里程碑。
- [x] 提供可运行的合成演示基线、CLI、单元测试和冒烟测试。
- [x] 使用 `uv.lock` 锁定依赖，启用 pre-commit 与 CI。
- [ ] 选定真实数据集，记录来源、许可证和固定训练 / 验证 / 测试划分。
- [ ] 扩展图像增强与 Gabor 等纹理特征，完成特征 × 分类器对比。
- [ ] 完成光照 / 噪声鲁棒性实验、推理演示与项目报告。

## 许可证

项目代码采用 [MIT License](LICENSE)。使用的公开数据集遵循其各自许可证；不要再分发许可证
不允许再分发的原始数据。
