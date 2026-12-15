# -*- coding: utf-8 -*-
"""
02_eda.py  探索性数据分析与可视化（全量 80 万行）
输出：figs/*.png、out/eda_findings.json
"""
import os, json, warnings
import numpy as np, pandas as pd, duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ⚠️ 顺序要紧：seaborn 的 set_style 会重置 font.sans-serif，必须放在设字体之前
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# 中文字体：Heiti SC 对报告用字覆盖最全（FreeType 实测 0 缺字），依次回退
# PingFang SC 缺「杀/稳」，Songti SC / Hiragino Sans GB 缺「−」，故不优先
for _f in ["Heiti SC", "Heiti TC", "Arial Unicode MS", "PingFang SC"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f, "Arial Unicode MS"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "out")
FIG = os.path.join(BASE, "figs")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

con = duckdb.connect()
df = con.execute(f"SELECT * FROM read_csv_auto('{os.path.join(DATA,'train.csv')}')").fetchdf()
print("载入:", df.shape)

findings = {}

# ---------- 图1：目标分布 ----------
plt.figure(figsize=(7, 4.5))
cnt = df["isDefault"].value_counts().sort_index()
bars = plt.bar(["正常(0)", "违约(1)"], cnt.values, color=["#4C78A8", "#E45756"])
for b, v in zip(bars, cnt.values):
    plt.text(b.get_x() + b.get_width()/2, v, f"{v:,}\n{v/len(df)*100:.2f}%",
             ha="center", va="bottom", fontsize=10)
plt.title("图1  目标变量分布：正负样本严重不均衡（违约率 19.95%）", fontsize=12)
plt.ylabel("样本数"); plt.ylim(0, cnt.max()*1.2)
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_target.png"); plt.close()

# ---------- 图2：缺失率 ----------
miss = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
miss = miss[miss > 0]
plt.figure(figsize=(9, 5))
plt.barh(miss.index[::-1], miss.values[::-1], color="#F58518")
plt.xlabel("缺失率 (%)")
plt.title(f"图2  字段缺失情况：{len(miss)}/47 个字段存在缺失", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_missing.png"); plt.close()
findings["n_missing_fields"] = int(len(miss))
findings["max_missing_field"] = str(miss.index[0])
findings["max_missing_rate"] = round(float(miss.values[0]), 2)

# ---------- 图3：贷款等级 vs 违约率 ----------
g = df.groupby("grade").agg(n=("isDefault", "size"), dr=("isDefault", "mean")).sort_index()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(g.index, g["dr"]*100, color="#54A24B")
ax.set_ylabel("违约率 (%)"); ax.set_xlabel("贷款等级（A最优 → G最差）")
for i, (n, d) in enumerate(zip(g["n"], g["dr"])):
    ax.text(i, d*100, f"{d*100:.1f}%", ha="center", va="bottom", fontsize=9)
ax2 = ax.twinx(); ax2.plot(g.index, g["n"], "o--", color="#B279A2")
ax2.set_ylabel("样本量")
plt.title("图3  贷款等级与违约率：等级每降一档，风险显著抬升", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_grade.png"); plt.close()
findings["grade_default_rate"] = {k: round(v*100, 2) for k, v in g["dr"].items()}
findings["grade_spread"] = round(float((g["dr"].max() - g["dr"].min())*100), 2)

# ---------- 图4：利率分箱 vs 违约率 ----------
df["ir_bin"] = pd.cut(df["interestRate"], bins=10)
ir = df.groupby("ir_bin", observed=True).agg(n=("isDefault", "size"), dr=("isDefault", "mean"))
plt.figure(figsize=(9, 4.5))
x = [f"{i.left:.1f}-{i.right:.1f}" for i in ir.index]
plt.plot(range(len(ir)), ir["dr"]*100, "o-", color="#E45756", lw=2)
plt.fill_between(range(len(ir)), ir["dr"]*100, alpha=.15, color="#E45756")
plt.xticks(range(len(ir)), x, rotation=45, fontsize=8)
plt.xlabel("贷款利率区间 (%)"); plt.ylabel("违约率 (%)")
plt.title("图4  利率分箱违约率：风险定价基本有效，但尾部段风险陡增", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_rate.png"); plt.close()

# ---------- 图5：月度放款趋势与违约率 ----------
df["issueDate"] = pd.to_datetime(df["issueDate"], errors="coerce")
df["ym"] = df["issueDate"].dt.to_period("M").astype(str)
m = df.groupby("ym").agg(n=("isDefault", "size"), dr=("isDefault", "mean"))
m = m[m.index >= "2008-01"]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(range(len(m)), m["n"], color="#4C78A8", alpha=.8)
ax.set_ylabel("放款笔数"); ax.set_xticks(range(0, len(m), 6))
ax.set_xticklabels(m.index[::6], rotation=45, fontsize=8)
ax2 = ax.twinx(); ax2.plot(range(len(m)), m["dr"]*100, color="#E45756", lw=2)
ax2.set_ylabel("违约率 (%)", color="#E45756")
plt.title("图5  放款趋势与违约率：2013 年后规模激增，违约率同步上行", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_trend.png"); plt.close()
findings["date_range"] = [str(df["issueDate"].min().date()), str(df["issueDate"].max().date())]
findings["monthly_records"] = int(len(m))

# ---------- 图6：负债收入比 DTI ----------
df["dti_bin"] = pd.cut(df["dti"], bins=[-1,10,20,30,40,50,100],
                       labels=["<10","10-20","20-30","30-40","40-50","50+"])
d = df.groupby("dti_bin", observed=True).agg(n=("isDefault","size"), dr=("isDefault","mean"))
plt.figure(figsize=(8, 4.5))
plt.bar(d.index.astype(str), d["dr"]*100, color="#B279A2")
for i, v in enumerate(d["dr"]*100):
    plt.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
plt.xlabel("负债收入比 DTI 区间"); plt.ylabel("违约率 (%)")
plt.title("图6  DTI 与违约率：偿债压力是最强的连续型风险信号之一", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_dti.png"); plt.close()
findings["dti_default_rate"] = {str(k): round(v*100, 2) for k, v in d["dr"].items()}

# ---------- 图7：数值特征相关性热力图 ----------
num_cols = ["loanAmnt","interestRate","installment","annualIncome","dti",
            "ficoRangeLow","ficoRangeHigh","openAcc","revolBal","revolUtil",
            "totalAcc","delinquency_2years","pubRec","isDefault"]
corr = df[num_cols].astype(float).corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, cbar_kws={"shrink": .8}, annot_kws={"size": 7})
plt.title("图7  核心数值特征相关性矩阵", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig7_corr.png"); plt.close()
findings["top_pos_corr"] = corr["isDefault"].drop("isDefault").sort_values(ascending=False).head(3).round(3).to_dict()
findings["top_neg_corr"] = corr["isDefault"].drop("isDefault").sort_values().head(3).round(3).to_dict()

# ---------- 图8：工作年限 & 房屋持有 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
order = ["< 1 year","1 year","2 years","3 years","4 years","5 years","6 years",
         "7 years","8 years","9 years","10+ years"]
e = df.groupby("employmentLength").agg(dr=("isDefault","mean")).reindex(order)
axes[0].bar(range(len(e)), e["dr"]*100, color="#4C78A8")
axes[0].set_xticks(range(len(e))); axes[0].set_xticklabels(order, rotation=45, fontsize=8)
axes[0].set_ylabel("违约率 (%)"); axes[0].set_title("工作年限 vs 违约率")
h = df.groupby("homeOwnership").agg(n=("isDefault","size"), dr=("isDefault","mean"))
axes[1].bar(h.index.astype(str), h["dr"]*100, color="#F58518")
for i, v in enumerate(h["dr"]*100):
    axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_xlabel("房屋持有状况编码"); axes[1].set_ylabel("违约率 (%)")
axes[1].set_title("房屋持有 vs 违约率")
plt.suptitle("图8  借款人画像维度与违约风险", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig8_profile.png"); plt.close()
findings["home_default_rate"] = {str(k): round(v*100, 2) for k, v in h["dr"].items()}

# ---------- 图9：贷款金额 & 期限 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for lab, c in [(0, "#4C78A8"), (1, "#E45756")]:
    axes[0].hist(df.loc[df.isDefault == lab, "loanAmnt"], bins=40, alpha=.55,
                 label=f"isDefault={lab}", color=c, density=True)
axes[0].set_xlabel("贷款金额"); axes[0].set_ylabel("密度"); axes[0].legend()
axes[0].set_title("贷款金额分布对比")
t = df.groupby("term").agg(n=("isDefault","size"), dr=("isDefault","mean"))
axes[1].bar(t.index.astype(str), t["dr"]*100, color="#54A24B")
for i, v in enumerate(t["dr"]*100):
    axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_xlabel("贷款期限（年）"); axes[1].set_ylabel("违约率 (%)")
axes[1].set_title("贷款期限 vs 违约率")
plt.suptitle("图9  贷款要素与违约风险", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig9_loan.png"); plt.close()
findings["term_default_rate"] = {str(k): round(v*100, 2) for k, v in t["dr"].items()}

with open(f"{OUT}/eda_findings.json", "w") as f:
    json.dump(findings, f, ensure_ascii=False, indent=2)
print("\n关键发现:", json.dumps(findings, ensure_ascii=False, indent=2)[:1200])
print("\n图表已保存至 figs/")
