# 实施层脚本（`实施/`）

> 建立于 **2026-09-21**（用户指示「需要纳入」）。
> **2026-12-01 发布版更新**：本目录脚本已改为可公开运行（路径由环境变量指定、负样本统一走参数化实现），
> 改动明细见文末「发布版改动（2026-12-01）」。下文「为什么有这个目录」到「勘误」为 2026-09-21 原记录，保留备查。

## 为什么有这个目录

`代码介绍.md`「架构原则」定的是：**金标准 = 总集篇，实施 = 子集**。
所以上层放**编号化的权威参考实现**（`NN_阶段_功能.py`，一份涵盖一类）；
而**各物种 / 各场景的具体实施脚本**放在本目录，**文件名沿用服务器原名**。

这样做的两个好处：
1. 上层保持"总集篇"的干净结构，不被各物种副本淹没
2. 本目录文件名与服务器路径逐字对应，查阅不需二次翻译

## 收录判据

**只收「服务器上仍在被调用」的实施脚本**。全库检索确认无人调用的，不纳入。

## 清单（服务器原件 md5）

| 文件 | 服务器原件 md5 | 归属的金标准 | 被谁调用 |
|---|---|---|---|
| `build_union_fa.py` | `08c846cb` | `05_正样本_序列提取.py` | 各 `build_*_union.py`、`14_组装_长度梯度.py` |
| `build_arab_union.py` | `8c57891f` | `03_正样本_并集.py` | `rebuild_512_finalize_eval.sh` 等 |
| `build_gh_union.py` | `dbc26392` | `03_正样本_并集.py` | `rebuild_512_finalize_eval.sh` 等 |
| `build_cotton_union_strict.py` | `a549f9fa` | `03_正样本_并集.py` | `rebuild_512_finalize_eval.sh` 等 |
| `build_rice_union.py` | `2bf131a6` | `03_正样本_并集.py` | `rice_autopilot.sh` |
| `build_gh_single_all.py` | `04561ee1` | `03_正样本_并集.py` | 各 `build_*_union.py` |
| `split_variety.py` | `786af906` | `07_切分_单物种_染色体隔离.py` | 各物种构建器 |
| `assemble_union_asym.sh` | `2e6af400` | `08_组装_数据集.sh` | `build_gh_union.py` |
| `build_union_asym.py` | `1aab572d` | `03_正样本_并集.py` + `04_过滤_读段三口径.py` | `assemble_union_asym.sh` |
| `p27_rice_union_all.sh` | `3e90748c` | `02_位点合并_并集判定.py` | `build_rice_union.py`、`rice_autopilot.sh` |
| `eval_cnn_probs.py` | `577374ea` | `09_评测_CNN基线_v2.py` | 各评测驱动（含 `15_评测_长度梯度_v3.sh`、迁移驱动） |
| `extract_hf_emb.py` | `48eb91d4` | `10_评测_大模型嵌入.py` | （已被 `10_评测_大模型嵌入.py` 取代：评测驱动现在调用后者） |
| `train_dnabert2_cls.py` | `09bba999` | `11_评测_嵌入分类.py` | （已被 `11_评测_嵌入分类.py` 取代：评测驱动现在调用后者） |

> **与主链的关系**：主链脚本是「总集篇」参考实现；本目录是各物种的具体实施（硬编码了物种的样本名、
> 参考基因组文件名、测试染色体等）。二者并存时，**以主链为经过验证的复现入口**（见根目录 `README.md`）；
> 本目录用于按论文实跑的物种配置逐物种重建数据集。

## 勘误（2026-09-21）：`fastdelong.py` 曾被误归档，已恢复

**事故**：归档时用 `grep 'fastdelong.py'`（**带 `.py` 后缀**）判"无人调用"，判为死代码并归档。
但 `_neg2_sigtest.py:11` 写的是：

```python
from fastdelong import fast_delong_test as delong_test
```

—— **import 语句没有 `.py` 后缀**，所以判据漏掉了这个真依赖，sigtest 一度被切断。

**处置**：立即从归档恢复 `fastdelong.py`（`500a1db5`，原件）。

**教训**：判"无人调用"必须**同时**匹配三种形式 ——
① 字面文件名（`X.py`）② `import X` / `from X import` ③ `importlib` 动态加载。

**发布版核对（2026-12-01）**：以三种形式检索本发布目录，**没有任何脚本导入 `fastdelong`**；
用到 DeLong 的三个入口（`11_评测_嵌入分类.py`、`26_分析_迁移差距_20261020.py`、`train_dnabert2_cls.py`）
一律改为加载仓库内的 `12_评测_DeLong检验.py`。`_neg2_sigtest.py`（二轮负样本显著性检验）不在发布目录内，
故 `fastdelong.py` 无需随仓库发布；若日后把该分析入口纳入，再确认其许可与来源。

## 发布版改动（2026-12-01）

只动路径与调用名，**不动算法**；逐文件校验和见根目录 `PROVENANCE.md`。

| 文件 | 改动 |
|---|---|
| `build_arab_union.py` `build_gh_union.py` `build_rice_union.py` `build_cotton_union_strict.py` `build_gh_single_all.py` `build_union_asym.py` | 写死的 `/data3/zyd/{00_genome,04_datasets}/...` → 由环境变量 `ECCDNA_ROOT` 拼接（`00_genome/`、`04_datasets/_union_build/`）；物种、样本名、测试染色体、NMS 半径、TE 诱饵比例等配置不变 |
| 同上四个 `build_*_union*.py` 的负样本调用 | `extract_negative_512.py`（长度写死在文件里）→ 上级目录统一实现 `06_负样本_严格.py --seq-len <L>`（窗口长度显式传入） |
| 同上四个脚本的正样本提取 | 调用同目录 `build_union_fa.py`（不变） |
| `build_union_fa.py` | samtools 由写死的 conda 环境绝对路径 → 环境变量 `SAMTOOLS` 或 PATH 查找 |
| `build_cotton_union_strict.py` | 删除未被使用的 `SAM` 常量（原为写死的绝对路径） |
| `split_variety.py` | 负样本同上改走 `06_负样本_严格.py --seq-len 512` |
| `assemble_union_asym.sh` | 路径改为 `ECCDNA_ROOT` 派生（`BUILD` / `DS` / `REF` 可用环境变量覆盖）；负样本同上 |
| `p27_rice_union_all.sh` | 调用仓库内 `02_位点合并_并集判定.py`；`BASE`（每样本三工具输出目录）、`OUT`、`REF` 可用环境变量覆盖，默认由 `ECCDNA_ROOT` 派生。**注意**默认 `BASE` 仍是 `00_intermediate/rice`；水稻现行 CM 口径（2026-10-19 起）的目录名与合并位点目录（`_union_build/rice27/`）请按实际位置用环境变量指定 |
| `eval_cnn_probs.py` | `import cnn_baseline` → 从上级目录加载 `09_评测_CNN基线_v2.py`（回退服务器同名模块） |
| `train_dnabert2_cls.py` | `from delong import delong_test` → 从仓库根加载 `12_评测_DeLong检验.py`（回退服务器 `delong.py`） |
| `extract_hf_emb.py` | 未改动。它是 `10_评测_大模型嵌入.py` 的早期副本（不含 `agront` / `plantcad2`），发布版驱动已改调后者，此文件仅作留痕 |
