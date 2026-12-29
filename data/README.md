# 数据目录说明

- `data/raw/`：原始数据，只读保存，不提交到 Git。
- `data/interim/`：中间处理结果，不提交到 Git。
- `data/processed/`：模型输入数据，可由脚本重建，不提交到 Git。
- `data/splits/`：固定的训练 / 验证 / 测试划分文件，**需要提交到 Git**。

数据集来源、许可证和引用方式记录在 [docs/dataset.md](../docs/dataset.md)。
不要提交原始图像、大型特征缓存或可能包含隐私信息的文件。
