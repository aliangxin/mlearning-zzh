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

## 协作与规范

- **开始开发前请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。**
- 所有改动通过功能分支 + Pull Request 合入 `main`，至少一名队友批准并通过 CI。
- 数据划分、实验口径和复现要求见 [docs/experiment_protocol.md](docs/experiment_protocol.md)。
- 数据集来源、许可证和划分信息记录在 [docs/dataset.md](docs/dataset.md)。
- 原始数据、处理后的数据和模型权重不进入 Git；划分文件和轻量级实验摘要需要提交。

## 快速开始

推荐使用 [uv](https://docs.astral.sh/uv/) 管理 Python 和依赖。项目默认使用 Python 3.13，
完整依赖版本保存在 `uv.lock`，CI 与本地使用同一份锁定结果。

```powershell
git clone https://github.com/aliangxin/mlearning-zzh.git
cd mlearning-zzh
uv sync --frozen --extra dev
uv run pytest -q
```

可选：安装提交前自动检查钩子（CI 仍会强制检查，不安装也不影响协作）：

```powershell
uv run pre-commit install
```

如果本机用户目录的 `.cache` 不可写，可以先设置项目内缓存路径再安装：
`$env:PRE_COMMIT_HOME = Join-Path $PWD ".pre-commit-cache"`。

不使用 `uv` 时，也可以用普通虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

macOS / Linux 激活虚拟环境使用 `source .venv/bin/activate`。

## 先跑通演示基线

在真实数据集准备好之前，可以先生成一组合成的织物纹理 / 瑕疵图像，完整跑通
“生成数据 → 训练 → 评估”流程：

```powershell
uv run fabric-defect make-demo-data
uv run fabric-defect train --config configs/demo.yaml --output outputs/demo
uv run fabric-defect evaluate --model outputs/demo/model.joblib --output outputs/demo/test_metrics.json
```

也可以使用 `uv run python -m fabric_defect ...` 调用同一个命令行入口。生成的
`data/raw/demo/` 和 `outputs/` 都被 `.gitignore` 忽略。

- `train` 只用训练集拟合，并在验证集上计算指标；**不会读取测试集**。
- `evaluate` 默认读取模型配置中的 `test_manifest`，只应在模型确定后用于最终评估。
- 训练输出包括 `model.joblib`、`metrics.json`、`config.yaml`；测试评估结果另存为
  `test_metrics.json`。

## 使用真实数据

1. 按 Issue 完成数据集确定、下载和固定划分，补全 `docs/dataset.md`。
2. 检查 `configs/baseline.yaml` 中的数据路径和训练参数。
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

## 当前基线能力

- **预处理**：缩放到固定尺寸；可选 `clahe` 增强。新增增强方式请扩展
  `src/fabric_defect/features.py`。
- **特征**：`glcm`（20 维）、`lbp`（10 维）、`hog`（维数随图像尺寸变化），可在配置中
  任意组合；新增特征只需注册到 `FEATURE_EXTRACTORS`。
- **分类器**：`svm`、`logistic_regression`、`random_forest`、`knn`，统一经过
  `StandardScaler` 包装；随机种子统一来自配置顶层 `seed`。
- **输出指标**：Accuracy、Precision、Recall、F1、ROC-AUC（两个类别都存在时）以及混淆矩阵。
- **演示数据**：`make-demo-data` 生成固定种子的合成图像和划分，仅用于流程验收和测试，
  不代表真实工业数据上的性能。

新增特征、分类器或数据划分时，请同步补充测试和实验记录；不要为了提升验证分数而修改测试集。

## 目录结构

```text
.
├─ .github/                    # CI、Issue 模板、PR 模板、Dependabot
├─ configs/                    # demo.yaml（合成演示）与 baseline.yaml（真实数据模板）
├─ data/                       # 数据说明；原始、中间、处理后的数据均被 Git 忽略
├─ docs/                       # 数据集卡片、实验协议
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
├─ CONTRIBUTING.md             # 多人协作流程
├─ .editorconfig               # 编辑器缩进与换行约定
├─ .gitattributes              # Git 文本 / 二进制与换行约定
├─ .pre-commit-config.yaml     # 提交前自动 lint 与格式化
├─ Makefile                    # 常用命令（非 Windows 环境可选）
├─ pyproject.toml              # 依赖、包与工具配置
├─ uv.lock                     # 锁定的依赖版本
└─ .python-version             # 项目 Python 版本
```

## 常用开发命令

```powershell
uv run ruff check .                  # lint
uv run ruff format .                 # 格式化
uv run ruff format --check .         # 只检查格式
uv run pytest -q                     # 测试
uv run pre-commit run --all-files    # 手动运行提交前检查
```

安装了 `make` 的环境可以直接使用 `make sync`、`make hooks`、`make check`、`make demo`。

修改依赖时编辑 `pyproject.toml`，运行 `uv lock` 和 `uv sync --extra dev`，然后把
`pyproject.toml` 与 `uv.lock` 一起提交。详细流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 当前状态

- [x] 建立多人协作流程、Issue / PR 模板和基础 CI。
- [x] 提供可运行的合成演示基线、CLI、单元测试和冒烟测试。
- [x] 使用 `uv.lock` 锁定依赖，启用 pre-commit 与运行时依赖 CI。
- [ ] 选定真实数据集并填写数据集卡片。
- [ ] 提交固定的训练 / 验证 / 测试划分。
- [ ] 扩展图像增强与 Gabor 等纹理特征，完成特征 × 分类器对比。
- [ ] 完成光照 / 噪声鲁棒性实验、推理演示与项目报告。

## 许可证

项目代码采用 [MIT License](LICENSE)。使用的公开数据集遵循其各自许可证，引用要求记录在
[docs/dataset.md](docs/dataset.md) 中；不要再分发许可证不允许再分发的原始数据。
