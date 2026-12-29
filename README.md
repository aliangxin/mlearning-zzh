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

```powershell
git clone https://github.com/aliangxin/mlearning-zzh.git
cd mlearning-zzh
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

macOS / Linux 激活虚拟环境使用 `source .venv/bin/activate`。

## 目录结构

```text
.
├─ .github/                 # CI、Issue 模板、PR 模板、Dependabot
├─ data/                    # 数据说明；原始和处理后数据被 Git 忽略
├─ docs/                    # 数据集卡片、实验协议
├─ src/fabric_defect/       # 项目 Python 包
├─ tests/                   # 自动化测试
├─ CONTRIBUTING.md          # 多人协作流程
├─ .editorconfig            # 编辑器缩进与换行约定
├─ .gitattributes           # Git 文本 / 二进制与换行约定
├─ requirements.txt         # 运行依赖
├─ requirements-dev.txt     # 开发和测试依赖
└─ pyproject.toml           # 包与工具配置
```

## 当前状态

- [x] 建立多人协作流程、Issue / PR 模板和基础 CI。
- [ ] 选定数据集并填写数据集卡片。
- [ ] 提交固定的训练 / 验证 / 测试划分。
- [ ] 完成第一个端到端基线（增强 → 纹理特征 → 分类器）。
- [ ] 完成特征与分类器组合对比、光照和噪声鲁棒性实验。
- [ ] 完成推理演示与项目报告。

## 许可证

项目代码采用 [MIT License](LICENSE)。使用的公开数据集遵循其各自许可证，引用要求记录在
[docs/dataset.md](docs/dataset.md) 中；不要再分发许可证不允许再分发的原始数据。
