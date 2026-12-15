# -*- coding: utf-8 -*-
"""
05_threshold.py  风控决策阈值分析（把模型分数翻译成业务动作）
输出：figs/fig14_threshold.png、figs/fig15_roc_ks.png、out/threshold_analysis.csv
"""
import os, json, warnings
import numpy as np, pandas as pd, duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
# 中文字体：Heiti SC 对报告用字覆盖最全（FreeType 实测 0 缺字），依次回退
for _f in ["Heiti SC", "Heiti TC", "Arial Unicode MS", "PingFang SC"]:
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f, "Arial Unicode MS"]; break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_score, recall_score, f1_score
import lightgbm as lgb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "out"); FIG = os.path.join(BASE, "figs")
RANDOM = 42

con = duckdb.connect()
tr = con.execute(f"SELECT * FROM read_csv_auto('{os.path.join(DATA,'train.csv')}')").fetchdf()

GRADE_MAP = {g: i + 1 for i, g in enumerate(list("ABCDEFG"))}
EMP_MAP = {"< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
           "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9, "10+ years": 10}
sub_map = {s: i + 1 for i, s in enumerate(sorted(set(tr["subGrade"].dropna())))}


def build(d):
    d = d.copy()
    d["issueDate"] = pd.to_datetime(d["issueDate"], errors="coerce")
    d["issue_year"] = d["issueDate"].dt.year
    d["issue_month"] = d["issueDate"].dt.month
    ecy = pd.to_datetime(d["earliesCreditLine"], errors="coerce", format="%b-%Y")
    d["credit_age"] = ((d["issueDate"] - ecy).dt.days / 365.25).clip(0, 60)
    d["grade_num"] = d["grade"].map(GRADE_MAP)
    d["subGrade_num"] = d["subGrade"].map(sub_map)
    d["emp_len"] = d["employmentLength"].map(EMP_MAP)
    d["fico_avg"] = (d["ficoRangeLow"] + d["ficoRangeHigh"]) / 2
    d["install_income"] = d["installment"] / (d["annualIncome"] / 12 + 1)
    d["loan_income"] = d["loanAmnt"] / (d["annualIncome"] + 1)
    d["revol_used"] = d["revolBal"] / (d["revolUtil"] / 100 + 1e-3)
    d["int_per_grade"] = d["interestRate"] / d["grade_num"]
    d["acc_util"] = d["openAcc"] / (d["totalAcc"] + 1)
    for c in ["homeOwnership", "verificationStatus", "purpose",
              "initialListStatus", "applicationType", "regionCode"]:
        d[c] = pd.Categorical(d[c]).codes
    X = d.drop(columns=[c for c in ["id", "isDefault", "grade", "subGrade", "employmentLength",
                                    "issueDate", "earliesCreditLine", "title", "postCode",
                                    "employmentTitle", "policyCode", "term"] if c in d.columns])
    return X.replace([np.inf, -np.inf], np.nan)


X = build(tr); y = tr["isDefault"].values
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM)
m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                       colsample_bytree=0.8, objective="binary", random_state=RANDOM,
                       n_jobs=-1, verbose=-1)
m.fit(X_tr, y_tr)
p = m.predict_proba(X_va)[:, 1]

# ---- 阈值扫描 ----
rows = []
for t in np.arange(0.05, 0.95, 0.05):
    pred = (p >= t).astype(int)
    if pred.sum() == 0:
        continue
    rows.append(dict(threshold=round(t, 2),
                     approve_rate=round(1 - pred.mean(), 4),
                     precision=round(precision_score(y_va, pred), 4),
                     recall=round(recall_score(y_va, pred), 4),
                     f1=round(f1_score(y_va, pred), 4),
                     bad_capture=round(pred[y_va == 1].mean(), 4),
                     false_reject=round(pred[y_va == 0].mean(), 4)))
tdf = pd.DataFrame(rows)
tdf.to_csv(f"{OUT}/threshold_analysis.csv", index=False)
print(tdf.to_string(index=False))

# ---- ROC / KS ----
fpr, tpr, thr = roc_curve(y_va, p)
ks = float(np.max(tpr - fpr))
ks_thr = float(thr[np.argmax(tpr - fpr)])
print(f"\nKS = {ks:.4f} @ threshold {ks_thr:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].plot(tdf["threshold"], tdf["precision"], "o-", label="精确率 Precision", color="#E45756")
axes[0].plot(tdf["threshold"], tdf["recall"], "s-", label="召回率 Recall", color="#4C78A8")
axes[0].plot(tdf["threshold"], tdf["f1"], "^--", label="F1", color="#54A24B")
axes[0].axvline(0.2, color="#999", ls=":", lw=1)
axes[0].set_xlabel("决策阈值"); axes[0].set_ylabel("指标值"); axes[0].legend()
axes[0].set_title("图14  阈值—精确率/召回率权衡（默认 0.5 会漏掉大量坏客户）")

axes[1].plot(fpr, tpr, lw=2, color="#4C78A8", label=f"ROC (AUC={roc_curve.__module__ and 0:.0f})" if False else "ROC 曲线")
axes[1].plot(fpr, tpr - fpr, lw=2, color="#E45756", label=f"KS 曲线 (KS={ks:.3f})")
axes[1].axvline(fpr[np.argmax(tpr - fpr)], color="#999", ls=":")
axes[1].plot([0, 1], [0, 1], "--", color="#bbb", lw=1)
axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR / KS"); axes[1].legend()
axes[1].set_title("图15  ROC 与 KS 曲线")
from sklearn.metrics import roc_auc_score
axes[1].get_lines()[0].set_label(f"ROC 曲线 (AUC={roc_auc_score(y_va,p):.4f})")
axes[1].legend()
plt.tight_layout(); plt.savefig(f"{FIG}/fig15_roc_ks.png"); plt.close()

plt.figure(figsize=(8, 4.6))
plt.plot(tdf["threshold"], tdf["bad_capture"] * 100, "o-", color="#E45756", label="坏客户拦截率")
plt.plot(tdf["threshold"], tdf["false_reject"] * 100, "s-", color="#4C78A8", label="好客户误杀率")
plt.xlabel("决策阈值"); plt.ylabel("比例 (%)"); plt.legend()
plt.title("图14b  阈值与拦截/误杀权衡")
plt.tight_layout(); plt.savefig(f"{FIG}/fig14_threshold.png"); plt.close()

json.dump(dict(ks=round(ks, 4), ks_threshold=round(ks_thr, 3),
               table=tdf.to_dict("records")),
          open(f"{OUT}/threshold_summary.json", "w"), ensure_ascii=False, indent=2)
print("阈值分析完成")
