# 贷款违约预测（Loan Default Prediction）

基于公开贷款违约赛题数据的完整建模 pipeline：数据概览与引擎基准测试 → EDA → 特征工程与建模 → SHAP 解释 → 阈值与 ROC-KS 分析 → 自动生成实验报告。脚本按 `00`–`07` 编号，可逐步运行也可整体复现。

## 目录结构

```
├── src/                    # 00_overview → 07_docx 共 8 个脚本
├── data/sample/            # 练习数据：20 万行抽样子集 + 提交样例 + 预览
├── results/                # 指标、特征重要性、阈值分析、提交结果
├── figures/                # 15 张结果图（含 SHAP / ROC-KS / 阈值曲线）
├── docs/EXPERIMENT_REPORT.html   # 完整实验报告
└── requirements.txt
```

## 练习数据 · 查看 / 下载

`data/sample/train_sample_200k.csv` 是从原始 80 万行训练集中**随机抽取的 20 万行子集**（固定随机种子），字段与原表完全一致，可直接跑通全部脚本；`train_preview_200.csv` 为前 200 行，便于在线查看结构；`sample_submit.csv` 是提交格式样例。

> 随仓库附带的数据均已脱敏、合成或来自公开数据集，不含个人身份信息、密钥或隐私内容。字段字典、数据来源与许可见 [`docs/DATA.md`](docs/DATA.md)。

## 运行 / 使用

### 环境准备

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 运行步骤

```bash
mkdir -p data
cp data/sample/train_sample_200k.csv data/train.csv
cp data/sample/sample_submit.csv data/sample_submit.csv

python src/00_overview.py     # 数据概览与字段画像
python src/02_eda.py          # 探索性分析
python src/03_model.py        # 建模 + SHAP + 生成 submission.csv
python src/05_threshold.py    # 阈值与 ROC-KS
python src/06_report.py       # 生成 HTML 实验报告
```

> 脚本以 `data/` 为输入目录（常量见各脚本 `DATA`）。原始全量 `train.csv`（167MB）与 `testA.csv` 未随仓库分发，获取方式见 `docs/DATA.md`。

## 结果摘要

预生成结果见 `results/`：`model_metrics.csv`（模型指标）、`feature_importance.csv`、`threshold_analysis.csv`（阈值-收益曲线）、`field_profile.csv`（字段画像）、`engine_bench.csv`（DuckDB / pandas 读取基准）；提交文件见 `results/submission.csv`。完整论述与图表见 `docs/EXPERIMENT_REPORT.html`。

## 复现与注意事项

- 脚本用 DuckDB 读取大文件，20 万行子集可在普通笔记本上快速跑完；全量 80 万行需 8GB 以上内存。
- `03_model.py` 需要 `data/testA.csv` 才能生成提交文件；仅用抽样子集时可跳过提交环节。
- 随机种子固定，同一依赖版本下结果一致。
- 阈值分析给出的最优阈值基于验证集，实际业务需结合成本矩阵重新标定。

## 许可

代码与文档采用 [MIT](LICENSE) 许可。原始数据权利归原提供方所有；第三方库与数据集请遵守各自许可与引用要求。
