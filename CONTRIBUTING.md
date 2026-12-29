# 多人协作指南

## 基本原则

1. 每个人使用自己的 GitHub 账号，不共用账号或凭据。
2. 不直接向 `main` 推送。每个任务从最新 `main` 创建独立分支，通过 Pull Request（PR）合入。
3. 每个 PR 至少获得 **1 名队友批准**，并通过必需的 `lint-and-test` 检查。
4. 一个 PR 只解决一个问题，尽量保持小规模、可审查。
5. 原始数据、处理后数据、模型权重、密钥和 `.env` 文件不提交到 Git。

`main` 分支启用了规则集：禁止强推和删除，要求 PR、至少一次批准、处理完审查对话，
并使用 Squash 方式合并。合并后自动删除远端分支。

## 首次配置

推荐使用 `uv`（项目默认 Python 3.13，依赖版本以 `uv.lock` 为准）：

```powershell
git clone https://github.com/aliangxin/mlearning-zzh.git
cd mlearning-zzh
git config user.name "你的名字"
git config user.email "你的 GitHub 邮箱或 noreply 邮箱"
uv sync --frozen --extra dev
```

可选地安装提交前钩子（不安装也不影响提交，CI 仍会强制检查）：

```powershell
uv run pre-commit install
```

如果 Windows 下提示用户目录的 `.cache` 无写入权限，可以先设置
`$env:PRE_COMMIT_HOME = Join-Path $PWD ".pre-commit-cache"` 再运行安装或手动检查。

如果本机没有 `uv`，可以使用普通虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

第一次推送时，按 Git Credential Manager 的提示在浏览器中登录并授权 GitHub。没有安装
pre-commit 钩子也不影响提交，CI 仍会执行相同的 lint、格式和测试检查。

## 日常开发流程

### 1. 从 Issue 开始

先搜索是否已有相同 Issue；没有就新建一个任务、Bug 或实验 Issue，说明目标、范围和验收标准。
当前已有从数据准备到演示的初始 Issues，可直接领取。

### 2. 同步并创建分支

```powershell
git switch main
git pull --ff-only
git switch -c feat/glcm-features-yourname
```

分支命名建议：

| 前缀 | 用途 | 示例 |
|---|---|---|
| `feat/` | 新功能、新模块 | `feat/lbp-features` |
| `fix/` | 修复错误 | `fix/split-leakage` |
| `exp/` | 实验代码与记录 | `exp/glcm-svm-noise` |
| `docs/` | 文档 | `docs/dataset-card` |
| `chore/` | 工程配置 | `chore/update-deps` |

### 3. 小步提交

```powershell
git status
git diff
git add 需要提交的文件
git commit -m "feat: add Gabor texture feature extraction"
```

提交信息使用 `feat:`、`fix:`、`exp:`、`docs:`、`test:`、`chore:` 等前缀。提交前确认没有加入
数据、权重、输出图片或敏感信息。安装 pre-commit 后，每次提交会自动运行 Ruff 检查和格式化。

### 4. 推送并创建 PR

```powershell
git push -u origin HEAD
```

在 GitHub 创建 PR，填写模板、关联 Issue（例如 `Closes #3`），并指定至少一名 Reviewer。
Reviewer 需要检查代码、复现方式与实验口径；需要修改时，在同一分支继续提交即可自动更新 PR。

请等待 `lint-and-test` 通过且审查对话全部解决后再合并。团队统一使用 **Squash and merge**。

### 5. 合并后清理

```powershell
git switch main
git pull --ff-only
git fetch --prune
git branch -D feat/glcm-features-yourname
```

只有确认 PR 已合并后才能删除本地分支。下个任务从最新的 `main` 重新开分支。

## 发生冲突时

不要把冲突留给 GitHub 网页强行解决。将最新 `main` 合并到功能分支：

```powershell
git switch main
git pull --ff-only
git switch feat/your-branch
git merge main
```

打开冲突文件，删除 `<<<<<<<`、`=======`、`>>>>>>>` 标记并保留正确内容，然后：

```powershell
git add 冲突文件
git commit
git push
```

不要在共享分支上使用 `git push --force`。如果同一文件频繁冲突，先沟通并由一人修改，
或把功能拆成更小的模块和 PR。

## 代码与依赖约定

- 代码放在 `src/fabric_defect/`，测试放在 `tests/`，实验配置放在 `configs/`。
- 依赖统一写在 `pyproject.toml`，不要手工编辑 `uv.lock`。
- 修改依赖后运行 `uv lock` 和 `uv sync --extra dev`，提交时同时包含 `pyproject.toml` 与 `uv.lock`。
- 新功能需要补充测试；提交前运行下面的本地检查。
- 数据清单、标签映射和配置格式不要静默变更；如确需变更，在 PR 中说明并同步更新文档和测试。

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run pre-commit run --all-files
```

改完后可以用合成演示快速验证 CLI 没有坏：

```powershell
uv run fabric-defect make-demo-data
uv run fabric-defect train --config configs/demo.yaml --output outputs/demo
uv run fabric-defect evaluate --model outputs/demo/model.joblib --output outputs/demo/test_metrics.json
```

## 数据与实验约定

- 数据负责人提交固定的 `train / val / test` 划分文件；所有人使用同一版本。
- `train` 只使用验证集选择模型；测试集只通过 `evaluate` 在最终评估时使用，不能用来调参。
- 亮度、对比度、噪声等退化只在测试阶段用于鲁棒性评估，不改变训练标签。
- 每次实验记录配置、随机种子、代码版本、指标和运行时间；只提交轻量级指标摘要。
- 代码优先放在 `src/` 与 `scripts/`，Notebook 适合探索，提交前清除输出并避免多人同时改同一 Notebook。
- 详细口径见 [docs/experiment_protocol.md](docs/experiment_protocol.md)。

现有 Issue 已按阶段拆好：确定数据集与固定划分（#3、#4）、增强与特征扩展（#5、#6）、
特征与分类器对比（#7）、鲁棒性实验（#8）、推理演示（#9）。领取任务后把 Issue 指派给自己，
并在 PR 中关联。
