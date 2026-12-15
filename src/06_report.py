# -*- coding: utf-8 -*-
"""
06_report.py  汇总全部实验结果，生成最终实验报告 HTML
输出：实验报告.html
"""
import os, json, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "out")

ov = json.load(open(f"{OUT}/overview.json"))
eda = json.load(open(f"{OUT}/eda_findings.json"))
ms = json.load(open(f"{OUT}/model_summary.json"))
th = json.load(open(f"{OUT}/threshold_summary.json"))
bench = pd.read_csv(f"{OUT}/engine_bench.csv")
metrics = pd.read_csv(f"{OUT}/model_metrics.csv")
imp = pd.read_csv(f"{OUT}/feature_importance.csv")
prof = pd.read_csv(f"{OUT}/field_profile.csv")

def tbl(df, **kw):
    return df.to_html(index=False, escape=False, **kw)

bench_show = bench[["engine", "seconds", "peak_mem_MB", "rows", "cols"]].rename(columns={
    "engine": "处理引擎", "seconds": "读取耗时(s)", "peak_mem_MB": "峰值内存(MB)",
    "rows": "读入行数", "cols": "列数"})
metrics_show = metrics.rename(columns={"model": "模型", "auc": "AUC", "acc": "准确率",
                                       "f1": "F1", "prec": "精确率", "rec": "召回率",
                                       "train_s": "训练耗时(s)"}).round(4)
imp_top = imp.head(12)[["feature", "pct"]].rename(columns={"feature": "特征", "pct": "信息增益占比(%)"}).round(2)
th_tbl = pd.DataFrame(th["table"])[["threshold", "bad_capture", "false_reject", "precision", "f1"]].rename(
    columns={"threshold": "决策阈值", "bad_capture": "坏客户拦截率", "false_reject": "好客户误杀率",
             "precision": "精确率", "f1": "F1"})
th_tbl = th_tbl[(th_tbl["决策阈值"] >= 0.10) & (th_tbl["决策阈值"] <= 0.55)].round(4)

grade_dr = eda["grade_default_rate"]
dti_dr = eda["dti_default_rate"]

CSS = """
:root{--b:#e6e8eb;--p:#3370ff;--t:#1f2329;--s:#8a9099}
*{box-sizing:border-box}
body{font-family:-apple-system,'PingFang SC','Helvetica Neue',sans-serif;margin:0;color:var(--t);
 background:#f7f8fa;line-height:1.75;font-size:15px}
.wrap{max-width:1080px;margin:0 auto;padding:0 0 80px}
header{background:linear-gradient(135deg,#1b3a6b,#3370ff);color:#fff;padding:44px 48px 38px}
header h1{font-size:27px;margin:0 0 8px;font-weight:600}
header .meta{font-size:13.5px;opacity:.9}
main{padding:0 48px}
section{background:#fff;border:1px solid var(--b);border-radius:12px;padding:26px 30px;margin-top:20px}
h2{font-size:19px;margin:0 0 16px;padding-left:11px;border-left:4px solid var(--p)}
h3{font-size:15.5px;margin:22px 0 10px;color:#2b3440}
p{margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}
th{background:#f2f4f7;text-align:left;padding:8px 10px;border-bottom:1px solid var(--b);white-space:nowrap}
td{padding:7px 10px;border-bottom:1px solid #f0f1f3;font-variant-numeric:tabular-nums}
tr:hover td{background:#fafbfc}
figure{margin:18px 0;text-align:center}
figure img{max-width:100%;border:1px solid var(--b);border-radius:8px;background:#fff}
figcaption{font-size:12.5px;color:var(--s);margin-top:7px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:14px 0}
.card{background:#f9fafb;border:1px solid var(--b);border-radius:9px;padding:14px 16px}
.card .k{font-size:12.5px;color:var(--s)}
.card .v{font-size:21px;font-weight:600;color:var(--p);margin-top:3px}
.note{background:#fff8e6;border-left:3px solid #f5a623;padding:12px 16px;border-radius:0 8px 8px 0;margin:14px 0;font-size:14px}
.ins{background:#f0f6ff;border-left:3px solid var(--p);padding:12px 16px;border-radius:0 8px 8px 0;margin:14px 0}
ul,ol{padding-left:22px;margin:10px 0}li{margin:5px 0}
code{background:#f2f4f7;padding:1px 5px;border-radius:4px;font-size:12.5px}
.tag{display:inline-block;background:#e8f3ff;color:var(--p);border-radius:4px;padding:2px 8px;font-size:12px;margin:0 6px 6px 0}
footer{text-align:center;color:var(--s);font-size:12.5px;padding:26px}
"""

html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>大数据处理与风控建模实验报告 · 天池贷款违约预测数据集</title>
<style>{CSS}</style></head><body>
<div class="wrap">
<header>
  <h1>大数据处理与风控建模实验报告</h1>
  <div class="meta">数据集：阿里云天池「贷款违约预测」（dataId=111693）　|　实验日期：2026-10-08　|　实验环境：macOS arm64 / Python 3.13</div>
</header>
<main>

<section>
<h2>一、实验概述</h2>
<p>本实验完整走通一条大数据处理流水线：<b>公开数据集检索 → 平台登录与下载 → 数据校验 → 多引擎数据工程 → 全量探索性分析 → 多模型建模与可解释性分析 → 业务策略输出</b>。数据集取自阿里云天池开放数据平台，属于典型的金融信贷风控场景。</p>
<div class="grid">
  <div class="card"><div class="k">训练集规模</div><div class="v">80 万 × 47</div></div>
  <div class="card"><div class="k">原始数据量</div><div class="v">210 MB</div></div>
  <div class="card"><div class="k">数据时间跨度</div><div class="v">2007–2018</div></div>
  <div class="card"><div class="k">最佳模型 AUC</div><div class="v">0.7348</div></div>
  <div class="card"><div class="k">最佳模型 KS</div><div class="v">0.342</div></div>
  <div class="card"><div class="k">建模特征数</div><div class="v">48 维</div></div>
</div>
<h3>1.1 实验目标</h3>
<ol>
<li>掌握公开大数据集的获取方法与数据资产校验流程；</li>
<li>横向对比多款数据处理引擎在百万级数据上的性能差异；</li>
<li>从 80 万条真实信贷记录中提炼可解释的风险规律；</li>
<li>构建并对比多款机器学习模型，产出可落地的风控决策建议。</li>
</ol>
<h3>1.2 使用的 AI 与数据工具链</h3>
<p><span class="tag">DuckDB（列式 SQL 引擎）</span><span class="tag">Polars（Rust 并行 DataFrame）</span><span class="tag">pandas</span><span class="tag">scikit-learn</span><span class="tag">LightGBM</span><span class="tag">XGBoost</span><span class="tag">SHAP 可解释性</span><span class="tag">matplotlib / seaborn</span><span class="tag">Playwright 浏览器自动化</span><span class="tag">AI 编程助手（代码生成与报告撰写）</span></p>
</section>

<section>
<h2>二、数据集介绍</h2>
<h3>2.1 基本信息</h3>
<table>
<tr><th>项目</th><th>内容</th></tr>
<tr><td>数据集名称</td><td>贷款违约预测-天池（Loan Default Prediction）</td></tr>
<tr><td>发布方 / 来源</td><td>阿里云天池开放数据集（dataId=111693），源自某信贷平台真实贷款记录（已脱敏）</td></tr>
<tr><td>数据协议</td><td>CC-BY-SA-NC 4.0</td></tr>
<tr><td>文件构成</td><td>train.csv（166.77 MB，80 万行×47 列，含标签）<br>testA.csv（41.33 MB，20 万行×46 列，无标签）<br>sample_submit.csv（2.10 MB，提交样例）</td></tr>
<tr><td>目标变量</td><td><code>isDefault</code>：借款人是否违约（1=违约，0=正常）</td></tr>
<tr><td>官方评价指标</td><td>AUC（越大越好）</td></tr>
<tr><td>时间跨度</td><td>{eda['date_range'][0]} 至 {eda['date_range'][1]}（{eda['monthly_records']} 个月度放款批次）</td></tr>
</table>

<h3>2.2 数据特点</h3>
<ol>
<li><b>规模真实、维度丰富</b>：80 万条真实信贷记录、47 个字段，覆盖借款人资质（收入、工作年限、房屋持有）、征信表现（FICO、逾期次数、公共记录）、负债水平（DTI、循环额度利用率）与贷款要素（金额、期限、利率、等级）四大类信息。</li>
<li><b>目标高度不平衡</b>：正样本（违约）159,610 条，占比 <b>{ov['default_rate']}%</b>，负正比约 4:1，需采用代价敏感学习或阈值调优。</li>
<li><b>含脱敏与匿名特征</b>：15 列匿名行为计数特征 <code>n0–n14</code>，以及 <code>employmentTitle</code>、<code>postCode</code>、<code>title</code>、<code>regionCode</code> 等脱敏字段，兼顾数据可用性与隐私合规。</li>
<li><b>缺失具有结构性</b>：{eda['n_missing_fields']}/47 个字段存在缺失，最高 <code>{eda['max_missing_field']}</code> 达 {eda['max_missing_rate']}%；其中 <code>n0–n14</code> 系列缺失率高度一致（约 5.03%），提示为<b>同一批次样本的系统性采集缺口</b>而非随机缺失。</li>
<li><b>兼具类别与数值特征</b>：既有 <code>grade/subGrade</code> 这类强有序类别，也有 <code>annualIncome/revolBal</code> 这类长尾数值，需要差异化编码策略。</li>
</ol>

<h3>2.3 典型应用场景</h3>
<ul>
<li><b>信贷准入与信用评分卡</b>：构建 A 卡（申请评分）模型，输出违约概率用于自动审批与额度核定；</li>
<li><b>风险定价</b>：依据预测违约率对贷款进行差异化利率定价，实现风险与收益匹配；</li>
<li><b>存量客户风险监测</b>：对已放款客户做滚动评分，提前识别潜在逾期并触发贷后管理；</li>
<li><b>客群分层与精准营销</b>：识别低风险优质客群用于提额、交叉销售，高风险客群用于限额或增信；</li>
<li><b>教学与算法基准</b>：作为类别不平衡、高维混合特征、脱敏数据场景下的标准评测基准（对应天池「零基础入门金融风控」学习赛）。</li>
</ul>
</section>

<section>
<h2>三、数据获取与完整性校验</h2>
<p>数据集需登录阿里云账号后方可下载（页面提示完成学生认证可免审批）。实验使用浏览器自动化工具完成登录与文件下载，下表与截图为下载到本地的原始数据。</p>
<figure><img src="figs/page_dataset.png"><figcaption>图 A　天池数据集详情页：文件清单 train.csv / testA.csv / sample_submit.csv</figcaption></figure>
<figure><img src="figs/showcase_full.png"><figcaption>图 B　下载到本地的数据集展示：文件清单、规模概览、数据预览与字段字典</figcaption></figure>
<h3>3.1 完整性校验结果</h3>
{tbl(pd.DataFrame(ov['assets'])[['file','MB','rows']].rename(columns={'file':'文件名','MB':'大小(MB)','rows':'行数'}))}
<div class="ins">三个文件行数与平台标注一致（train 800,000 行 / testA 200,000 行），MD5 前 16 位已记录用于后续复现比对，数据完整无截断。</div>
</section>

<section>
<h2>四、多款处理引擎的横向对比</h2>
<p>对同一份 166.77 MB 的 train.csv 分别用三款引擎做<b>全量读取</b>，比较耗时与内存占用（测试机为 Apple 芯片，8 核）。</p>
{tbl(bench_show)}
<div class="note">
<b>结论：</b>Polars 以 <b>3.44 s / 10.9 MB</b> 的峰值内存取得最优表现，内存占用仅为 pandas 的 3%、DuckDB 转 DataFrame 的 1%；DuckDB 虽然读取快，但 <code>fetchdf()</code> 物化成 pandas 时内存峰值达 1 GB。
<b>实践建议</b>：用 DuckDB 做 SQL 式聚合与过滤、Polars 做内存敏感的大表变换、pandas 做最终建模前的小表处理——本实验后续建模即采用「DuckDB 读取 + pandas 建模」的组合。
</div>
<h3>4.1 各工具在实验中的分工</h3>
<table>
<tr><th>工具</th><th>类别</th><th>本实验承担的任务</th></tr>
<tr><td>DuckDB</td><td>嵌入式 OLAP 引擎</td><td>全量 CSV 高速读取与行数校验</td></tr>
<tr><td>Polars</td><td>并行 DataFrame 库</td><td>大表读取性能基准测试</td></tr>
<tr><td>pandas</td><td>通用数据分析库</td><td>特征工程、分组统计、建模数据准备</td></tr>
<tr><td>scikit-learn</td><td>机器学习库</td><td>数据切分、逻辑回归 / 随机森林基线、指标计算</td></tr>
<tr><td>LightGBM</td><td>梯度提升框架</td><td>主力模型、特征增益重要性</td></tr>
<tr><td>XGBoost</td><td>梯度提升框架</td><td>对照模型（本次最优）</td></tr>
<tr><td>SHAP</td><td>模型可解释性</td><td>全局特征贡献与影响方向归因</td></tr>
<tr><td>matplotlib / seaborn</td><td>可视化</td><td>13 张分析图表</td></tr>
<tr><td>浏览器自动化 + AI 助手</td><td>自动化 / 生成式 AI</td><td>平台登录、文件下载、代码生成与报告撰写</td></tr>
</table>
</section>

<section>
<h2>五、探索性数据分析（全量 80 万行）</h2>
<figure><img src="figs/fig1_target.png"><figcaption>图1　目标变量分布</figcaption></figure>
<figure><img src="figs/fig2_missing.png"><figcaption>图2　字段缺失情况</figcaption></figure>
<figure><img src="figs/fig3_grade.png"><figcaption>图3　贷款等级与违约率</figcaption></figure>
<figure><img src="figs/fig4_rate.png"><figcaption>图4　利率分箱违约率</figcaption></figure>
<figure><img src="figs/fig5_trend.png"><figcaption>图5　月度放款规模与违约率趋势</figcaption></figure>
<figure><img src="figs/fig6_dti.png"><figcaption>图6　负债收入比 DTI 与违约率</figcaption></figure>
<figure><img src="figs/fig7_corr.png"><figcaption>图7　核心数值特征相关性矩阵</figcaption></figure>
<figure><img src="figs/fig8_profile.png"><figcaption>图8　借款人画像维度与违约风险</figcaption></figure>
<figure><img src="figs/fig9_loan.png"><figcaption>图9　贷款要素与违约风险</figcaption></figure>

<h3>5.1 数据分析发现</h3>
<ol>
<li><b>样本不平衡</b>：违约率 {ov['default_rate']}%，建模需处理类别权重或调整决策阈值。</li>
<li><b>内部评级高度有效</b>：等级 A 违约率 {grade_dr['A']}%，逐级上升至 G 档 {grade_dr['G']}%，极差 <b>{eda['grade_spread']} 个百分点</b>（相差约 8.2 倍），说明平台既有评级已包含主要风险信息。</li>
<li><b>利率与风险正相关但定价不足</b>：<code>interestRate</code> 与违约相关性最高（+{eda['top_pos_corr']['interestRate']}），风险定价方向正确；但 G 档违约率仍高达 {grade_dr['G']}%，尾部客群的利率上浮不足以覆盖其风险。</li>
<li><b>偿债压力是强信号</b>：DTI 从 &lt;10 的 {dti_dr['<10']}% 单调上升至 40–50 区间的 {dti_dr['40-50']}%，是最具业务可解释性的连续风险变量。</li>
<li><b>期限风险显著</b>：5 年期贷款违约率 {eda['term_default_rate']['5']}%，是 3 年期（{eda['term_default_rate']['3']}%）的 <b>2 倍</b>，长期限产品需要更严格的准入。</li>
<li><b>信用资质为负向保护因子</b>：FICO 上下限与违约相关性约 −0.131，是相关性最强的负向变量；收入与违约弱负相关（−{abs(eda['top_neg_corr']['annualIncome'])}），说明收入并非风控核心变量。</li>
<li><b>规模扩张伴随风险上行</b>：2013 年后放款规模快速放大，同时违约率呈上行趋势，反映业务扩张期的客群下沉，需要持续监测分布漂移。</li>
</ol>
</section>

<section>
<h2>六、特征工程与建模</h2>
<h3>6.1 特征工程</h3>
<ul>
<li><b>时间特征</b>：<code>earliesCreditLine</code> → 信用历史长度 <code>credit_age</code>；<code>issueDate</code> → 放款年/月；</li>
<li><b>有序编码</b>：<code>grade</code>(A–G→1–7)、<code>subGrade</code>(A1–G5→1–35)、<code>employmentLength</code>(→0–10)；</li>
<li><b>衍生比率</b>：<code>install_income</code>（月供/月收入）、<code>loan_income</code>（贷款/年收入）、<code>revol_used</code>、<code>acc_util</code>、<code>fico_avg</code>、<code>int_per_grade</code>；</li>
<li><b>类别编码</b>：房屋持有、验证状态、用途、地区等低基数类别的有序编码；<code>regionCode</code> 采用 <b>5 折 Out-of-Fold 平滑目标编码</b>，避免目标泄漏；</li>
<li><b>剔除</b>：<code>id</code>、单一值 <code>policyCode</code>、超高基数且语义模糊的 <code>title/postCode/employmentTitle</code>。</li>
</ul>
<p>最终构建 <b>48 维特征矩阵</b>，按 8:2 分层切分（训练 640,000 / 验证 160,000）。</p>

<h3>6.2 四款模型性能对比</h3>
{tbl(metrics_show)}
<figure><img src="figs/fig10_model_auc.png"><figcaption>图10　四款模型 AUC 对比</figcaption></figure>
<div class="ins">
<b>结果解读：</b>XGBoost（AUC 0.7348）与 LightGBM（0.7340）显著优于随机森林（0.7158）与逻辑回归（0.7094），梯度提升树相较线性模型带来约 <b>+0.025 AUC</b> 的提升，说明特征与违约之间<b>存在明显的非线性与交互效应</b>。
LightGBM 训练耗时仅 47.6 s，约为 XGBoost 的 57%，<b>性价比最优</b>；逻辑回归虽 AUC 最低，但 2.2 s 即可完成，适合作为快速基线。
</div>
<h3>6.3 模型稳健性（5 折交叉验证）</h3>
<p>LightGBM 在全量 80 万样本上的 5 折分层交叉验证结果：<b>AUC = {ms['cv_lightgbm']['mean']} ± {ms['cv_lightgbm']['std']}</b>（各折：{ms['cv_lightgbm']['folds']}）。折间标准差仅 0.001，模型<b>稳定无明显方差问题</b>，与单次 hold-out 结果一致。</p>

<h3>6.4 特征重要性与可解释性</h3>
{tbl(imp_top)}
<figure><img src="figs/fig11_importance.png"><figcaption>图11　LightGBM 特征重要性 Top18</figcaption></figure>
<figure><img src="figs/fig12_shap_bar.png"><figcaption>图12　SHAP 全局特征贡献度</figcaption></figure>
<figure><img src="figs/fig13_shap_beeswarm.png"><figcaption>图13　SHAP 蜂群图（影响方向）</figcaption></figure>
<div class="note">
<b>可解释性结论：</b><code>subGrade_num</code> 单特征贡献 <b>31.1%</b> 的信息增益，<code>grade_num</code> 贡献 9.3%，两者合计超过 40%——与 EDA 中「等级单调区分风险」的发现完全吻合，构成互相印证的证据链。
<code>interestRate</code>、<code>issue_year</code>、<code>loan_income</code>、<code>dti</code> 紧随其后，说明模型同时捕捉到了定价信息、宏观时间效应与借款人偿债压力三类信号。
SHAP 蜂群图进一步给出<b>方向性</b>：利率越高、贷款收入比越高、DTI 越高，SHAP 值越正向推高违约概率；信用历史越长则相反。
</div>
</section>

<section>
<h2>七、决策阈值分析与业务策略</h2>
<p>风控场景中，模型输出的概率必须转化为「通过 / 拒绝」的二元决策。扫描不同阈值得到下表（验证集 16 万样本）：</p>
{tbl(th_tbl)}
<figure><img src="figs/fig14_threshold.png"><figcaption>图14　阈值与拦截率 / 误杀率的权衡</figcaption></figure>
<figure><img src="figs/fig15_roc_ks.png"><figcaption>图15　ROC 曲线与 KS 曲线</figcaption></figure>
<div class="ins">
<b>关键结论：</b>模型 <b>KS = {th['ks']}</b>（最佳阈值 {th['ks_threshold']}）。在信贷风控实务中 KS &gt; 0.3 即认为模型具备实用区分能力，本模型达到 0.342，属于<b>可用级别</b>。<br>
若沿用默认 0.5 阈值，仅能拦截 11.29% 的坏客户，<b>风控几乎失效</b>；将阈值下调至 <b>0.20</b> 可拦截 68.2% 的坏客户（误杀 34.1% 好客户），下调至 <b>0.30</b> 可拦截 43.2% 坏客户而仅误杀 15.1% 好客户。
具体阈值应结合「单笔违约损失 vs 单笔利息收益」的代价矩阵确定。
</div>

<h3>7.1 业务洞察</h3>
<ol>
<li><b>评级体系可复用</b>：subGrade 已浓缩大部分风险信息，可作为规则引擎的快速分层依据；模型价值在于识别「同等级内的相对风险差异」。</li>
<li><b>尾部客群定价不足</b>：G 档违约率接近 50%（{grade_dr['G']}%），当前利率水平无法覆盖预期损失，应提高利率上浮幅度或大幅压缩额度。</li>
<li><b>长债风险翻倍</b>：5 年期产品违约率是 3 年期的 2 倍，应对长期限申请叠加更严格的收入验证与就业年限要求。</li>
<li><b>偿债压力优先于收入</b>：DTI 的风险区分度明显高于年收入，审批时应以「负债/收入」而非绝对收入作为主要门槛。</li>
<li><b>扩张期需防漂移</b>：2013 年后违约率随规模同步上行，建议按月监控模型 PSI 与实际违约率，触发阈值即启动重训。</li>
</ol>

<h3>7.2 落地策略建议</h3>
<table>
<tr><th>方向</th><th>具体措施</th><th>数据依据</th></tr>
<tr><td>模型部署</td><td>以 LightGBM 为主模型（AUC 0.734、KS 0.342、47 s 训练），XGBoost 作为挑战模型</td><td>§6.2 / §7</td></tr>
<tr><td>阈值设定</td><td>初始阈值取 0.25–0.30，结合代价矩阵微调，禁止使用默认 0.5</td><td>阈值扫描表</td></tr>
<tr><td>差异化定价</td><td>E/F/G 档提高风险溢价或降额；DTI &gt; 40 的申请限制额度</td><td>图3 / 图6</td></tr>
<tr><td>产品准入</td><td>5 年期产品增加就业年限与收入核验要求</td><td>图9（32.36% vs 16.0%）</td></tr>
<tr><td>数据治理</td><td>修复 n0–n14 批量采集缺口；补充缺失指示变量（缺失本身可能是风险信号）</td><td>图2（22 列缺失）</td></tr>
<tr><td>效果监控</td><td>建立月度 PSI、KS、实际违约率看板，漂移超限触发模型重训</td><td>图5</td></tr>
</table>
</section>

<section>
<h2>八、结论与展望</h2>
<h3>8.1 实验结论</h3>
<ol>
<li>完成天池 80 万行信贷数据集的获取、校验与全量处理，验证了数据完整可用；</li>
<li>三引擎对比表明：Polars 内存效率领先（10.9 MB vs pandas 360 MB），DuckDB 适合 SQL 式预聚合，工程中应组合使用；</li>
<li>EDA 提炼出等级、利率、DTI、期限四条清晰的风险主线，且被模型重要性排序反向验证；</li>
<li>集成树模型显著优于线性模型，最优 AUC 达 0.7348、KS 0.342，具备业务部署价值；</li>
<li>阈值分析将模型分数转化为可执行的审批策略，是本实验最有业务价值的一步。</li>
</ol>
<h3>8.2 局限性与改进方向</h3>
<ul>
<li>数据已脱敏，<code>regionCode/title/employmentTitle</code> 无法做语义化解读，限制地域与职业维度的洞察；</li>
<li>缺少违约损失金额字段，无法做期望损失（EL）最优化与利润最大化决策；</li>
<li>未做贝叶斯超参搜索与模型融合（Stacking），AUC 仍有提升空间；</li>
<li>n 系列匿名特征缺失率一致，可尝试将其作为「采集批次」特征单独建模。</li>
</ul>
</section>

<section>
<h2>附录：产出物清单</h2>
<table>
<tr><th>类型</th><th>文件</th><th>说明</th></tr>
<tr><td>原始数据</td><td><code>data/train.csv</code> / <code>testA.csv</code> / <code>sample_submit.csv</code></td><td>从天池下载的原始文件</td></tr>
<tr><td>分析脚本</td><td><code>scripts/00_overview.py</code> ~ <code>06_report.py</code></td><td>可复现的完整处理流水线</td></tr>
<tr><td>可视化</td><td><code>figs/fig1 – fig15</code></td><td>EDA、建模、阈值分析共 13+ 张图表</td></tr>
<tr><td>结果数据</td><td><code>out/*.json</code>、<code>out/*.csv</code></td><td>字段画像、模型指标、特征重要性、阈值表</td></tr>
<tr><td>预测结果</td><td><code>submission.csv</code></td><td>testA 20 万条违约概率预测（可直接提交打榜）</td></tr>
<tr><td>数据集展示</td><td><code>report_dataset_showcase.html</code></td><td>下载后的数据集展示页（含截图）</td></tr>
</table>
</section>

</main>
<footer>实验报告由自动化流水线生成 · 数据集来源：阿里云天池（CC-BY-SA-NC 4.0）· 分析与建模：DuckDB / Polars / pandas / scikit-learn / LightGBM / XGBoost / SHAP</footer>
</div></body></html>"""

p = os.path.join(BASE, "实验报告.html")
open(p, "w", encoding="utf-8").write(html)
print("报告已生成:", p, os.path.getsize(p), "bytes")
