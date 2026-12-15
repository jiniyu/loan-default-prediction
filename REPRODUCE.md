# 复现指南

本仓库的图表与结果由脚本生成。本文说明如何从零跑通、需要哪些数据、以及两个必须提前知道的坑。

## 0. 先读这两条（重要）

**坑 1：脚本需要 `testA.csv`，但仓库没有提供。**
`00_overview.py` 和 `03_model.py` 都会读取 `data/testA.csv`。而 `data/sample/` 里只有 `train_sample_200k.csv` 和 `sample_submit.csv`，**没有 testA**。因此 README 里「20 万行子集可直接跑通全部脚本」的说法不成立——仅用随仓库数据，会在 `00_overview.py` 的 `os.path.getsize(data/testA.csv)` 处直接 `FileNotFoundError`。

两种解法（选一）：
- **A（推荐，完整复现）**：到天池「贷款违约预测」赛题页下载全量 `train.csv`、`testA.csv`、`sample_submit.csv`，放到 `data/`。这是原实验的真实数据来源。
- **B（仅练流程，用 sample）**：把训练集子集复制成两份来占位——
  ```bash
  mkdir -p data
  cp data/sample/train_sample_200k.csv data/train.csv
  cp data/sample/train_sample_200k.csv data/testA.csv      # 仅占位，非真实测试集
  cp data/sample/sample_submit.csv data/sample_submit.csv
  ```
  注意：此时 `testA.csv` 带 `isDefault` 列且就是训练集的副本，`submission.csv` 的预测值**没有打榜意义**，只用于验证脚本能跑通。`03_model.py` 里 `build(te)` 会在测试集上找不到 `isDefault`（已被 drop），逻辑仍可执行；但请勿把这种方式得到的 AUC 当作真实性能。

**坑 2：脚本的输出目录与仓库预置结果目录不一致。**
脚本实际写入 `out/`（JSON/CSV）与 `figs/`（PNG），而仓库里预置的 `results/` 和 `figures/` 是历史产物快照。二者不会自动同步：

| 脚本声明的输出 | 仓库中预置的对应目录 |
|---|---|
| `out/*.csv`, `out/*.json` | `results/` |
| `figs/fig*.png` | `figures/` |
| `submission.csv`（仓库根） | `results/submission.csv` |
| `实验报告.html`（仓库根） | `docs/EXPERIMENT_REPORT.html` |

因此运行脚本后，新结果会写到 `out/` 和 `figs/`（这两个目录被 `.gitignore` 忽略，不会污染 git）；`results/` 与 `figures/` 是上次运行的历史存档，不会自动更新。想用新结果替换存档，需运行后自行 `cp out/* results/` 和 `cp figs/* figures/`。

## 一、环境准备

已在 Python 3.13 / macOS arm64 上验证。依赖版本全部锁定在 `requirements.txt`：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

版本锁定说明：
- `polars` 和 `xgboost` 原先遗漏在依赖清单外，`01_engine_bench.py` 与 `03_model.py` 会 `ModuleNotFoundError`，现已补齐。
- `xgboost==3.4.1`、`lightgbm==4.7.0`、`shap==0.52.0` 下，`03_model.py` 用到的 `XGBClassifier(early_stopping_rounds=...)`、`LGBMClassifier` 的 `callbacks=[early_stopping(...)]`、`shap.TreeExplainer(lgbm).shap_values()` 均已实测可用。
- 图表字体依赖系统中文字体（脚本按 `Heiti SC → Heiti TC → Arial Unicode MS → PingFang SC` 顺序回退）。Linux 若无这些字体会出现方块，属正常现象，不影响数值结果。

## 二、准备数据

按上面「坑 1」选 A 或 B，最终 `data/` 下应有三个文件：

```
data/train.csv          训练数据（带 isDefault 列）
data/testA.csv          测试数据
 data/sample_submit.csv  提交格式样例
```

## 三、按顺序运行

所有脚本都从**仓库根目录**执行，且用 `__file__` 定位路径，因此不依赖当前工作目录（例外：`01_engine_bench.py` 默认读相对路径 `data/train.csv`，需在仓库根运行）。

```bash
python src/00_overview.py       # 数据体检 → out/overview.json, field_profile.csv, data_preview.csv
python src/01_engine_bench.py   # pandas/Polars/DuckDB 三引擎对比 → out/engine_bench.csv（需 polars）
python src/02_eda.py            # 9 张 EDA 图 → figs/fig1-9.png, out/eda_findings.json
python src/03_model.py          # 四模型对比 + SHAP → figs/fig10-13.png, out/model_*.csv/json, submission.csv
python src/04_showcase.py       # 数据集展示页 → report_dataset_showcase.html（依赖 00 的产出）
python src/05_threshold.py      # 阈值与 ROC-KS → figs/fig14-15.png, out/threshold_*.csv/json
python src/06_report.py         # 汇总 HTML 报告 → 实验报告.html（依赖前序全部产出）
```

`06_report.py` 读取 `out/` 下 5 个 JSON + 4 个 CSV，必须等 `00/01/02/03/05` 都跑完再执行，否则 `FileNotFoundError`。

`07_docx.py` 是把报告转成 Word 的辅助脚本，依赖本机 WorkBuddy 的 `editor_sdk`（路径写死在脚本里），**不属于标准复现链路**，普通环境可忽略。

## 四、复现结果核对

用**全量 80 万行**数据、上述锁定版本，`results/` 中的历史存档为参考基准：

- `model_metrics.csv`：4 个模型的 AUC / 准确率 / F1 / 精确率 / 召回率 / 训练耗时
- `model_summary.json`：5 折交叉验证均值与标准差、Top15 特征
- `threshold_summary.json`：KS 值、最佳阈值、阈值扫描表

若用 20 万行子集（方案 B），数值会与存档不同——这是数据量差异，不是代码问题。随机种子固定为 `42`，同一版本 + 同一份数据结果可复现。

## 五、常见问题

- **`FileNotFoundError: data/testA.csv`** → 没按坑 1 准备 testA，见上。
- **`ModuleNotFoundError: polars` / `xgboost`** → 没装全依赖，重装 `pip install -r requirements.txt`。
- **中文显示为方块** → 缺中文字体；数值不受影响，可安装 Heiti SC 或 PingFang SC。
- **`06_report.py` 报缺文件** → 前序脚本没跑全，按第三节顺序重跑。
- **内存不足** → 全量 80 万行建议 ≥8GB 内存；或用 20 万行子集练流程。
