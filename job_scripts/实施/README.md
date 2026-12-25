# 数据集构建与评测脚本

本目录按材料和数据集提供构建与评测入口。请先设置数据根目录及所需的软件环境。

- 棉属数据集使用 build_cotton_union_strict.py，拟南芥和水稻分别使用 build_arab_union.py、build_rice_union.py。
- 染色体划分和正样本窗口构建分别见 split_variety.py 和 build_union_fa.py。
- 模型评测脚本包括 extract_hf_emb.py、train_dnabert2_cls.py 和 eval_cnn_probs.py。

详见[输入文件说明](../../INPUTS.md)、[运行环境](../../ENVIRONMENT.md)和[结果索引](../../NUMERICAL_INDEX.md)。
