# -*- coding: utf-8 -*-
"""
03_model.py  特征工程 + 多模型对比 + 可解释性分析
模型：LogisticRegression / RandomForest / LightGBM / XGBoost
输出：out/model_metrics.csv、out/feature_importance.csv、figs/fig10-12、submission.csv
"""
import os, json, time, warnings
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

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
import lightgbm as lgb, xgboost as xgb

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "out"); FIG = os.path.join(BASE, "figs")
RANDOM = 42

con = duckdb.connect()
tr = con.execute(f"SELECT * FROM read_csv_auto('{os.path.join(DATA,'train.csv')}')").fetchdf()
te = con.execute(f"SELECT * FROM read_csv_auto('{os.path.join(DATA,'testA.csv')}')").fetchdf()
print("原始:", tr.shape, te.shape)

# ============ 特征工程 ============
GRADE_MAP = {g: i + 1 for i, g in enumerate(list("ABCDEFG"))}
EMP_MAP = {"< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
           "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9, "10+ years": 10}


def build(df, y=None, target_enc=None):
    d = df.copy()
    # 时间
    d["issueDate"] = pd.to_datetime(d["issueDate"], errors="coerce")
    d["issue_year"] = d["issueDate"].dt.year
    d["issue_month"] = d["issueDate"].dt.month
    ecy = pd.to_datetime(d["earliesCreditLine"], errors="coerce", format="%b-%Y")
    d["credit_age"] = (d["issueDate"] - ecy).dt.days / 365.25
    d["credit_age"] = d["credit_age"].clip(0, 60)
    # 等级 / 年限
    d["grade_num"] = d["grade"].map(GRADE_MAP)
    sub = sorted(set(d["subGrade"].dropna()))
    smap = {s: i + 1 for i, s in enumerate(sub)}
    d["subGrade_num"] = d["subGrade"].map(smap)
    d["emp_len"] = d["employmentLength"].map(EMP_MAP)
    # 衍生比率
    d["fico_avg"] = (d["ficoRangeLow"] + d["ficoRangeHigh"]) / 2
    d["install_income"] = d["installment"] / (d["annualIncome"] / 12 + 1)
    d["loan_income"] = d["loanAmnt"] / (d["annualIncome"] + 1)
    d["revol_used"] = d["revolBal"] / (d["revolUtil"] / 100 + 1e-3)
    d["int_per_grade"] = d["interestRate"] / d["grade_num"]
    d["acc_util"] = d["openAcc"] / (d["totalAcc"] + 1)
    # 类别编码（有序/低基数）
    for c in ["homeOwnership", "verificationStatus", "purpose",
              "initialListStatus", "applicationType", "regionCode"]:
        d[c] = pd.Categorical(d[c]).codes
    # 目标编码（高基数 regionCode）
    if target_enc is not None:
        d["regionCode_te"] = d["regionCode"].map(target_enc).fillna(0.2)
    drop = ["id", "isDefault", "grade", "subGrade", "employmentLength", "issueDate",
            "earliesCreditLine", "title", "postCode", "employmentTitle", "policyCode", "term"]
    drop = [c for c in drop if c in d.columns]
    X = d.drop(columns=drop)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


# ---- OOF 目标编码（防止泄漏）----
y_all = tr["isDefault"].values
X_tmp = build(tr)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM)
region_te = pd.Series(index=X_tmp.index, dtype=float)
global_mean = y_all.mean()
for tri, vai in skf.split(X_tmp, y_all):
    m = pd.Series(y_all[tri]).groupby(X_tmp["regionCode"].iloc[tri].values).agg(["mean", "count"])
    smooth = (m["mean"] * m["count"] + global_mean * 20) / (m["count"] + 20)
    region_te.iloc[vai] = X_tmp["regionCode"].iloc[vai].map(smooth).fillna(global_mean).values
full_te = pd.Series(y_all).groupby(X_tmp["regionCode"].values).agg(["mean", "count"])
full_te = (full_te["mean"] * full_te["count"] + global_mean * 20) / (full_te["count"] + 20)
full_te_dict = full_te.to_dict()

X = build(tr, target_enc=region_te)
X_test = build(te, target_enc=full_te_dict)
y = tr["isDefault"].values
print("特征矩阵:", X.shape)

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM)
print("训练/验证:", X_tr.shape, X_va.shape)

metrics = []
preds_va = {}

# ---- 1. 逻辑回归 ----
t0 = time.time()
sc = StandardScaler().fit(X_tr.fillna(0))
lr = LogisticRegression(max_iter=200, C=0.1, class_weight="balanced")
lr.fit(sc.transform(X_tr.fillna(0)), y_tr)
p = lr.predict_proba(sc.transform(X_va.fillna(0)))[:, 1]
metrics.append(dict(model="LogisticRegression", auc=roc_auc_score(y_va, p),
                    acc=accuracy_score(y_va, p > .5), f1=f1_score(y_va, p > .5),
                    prec=precision_score(y_va, p > .5), rec=recall_score(y_va, p > .5),
                    train_s=round(time.time() - t0, 1)))
preds_va["LogisticRegression"] = p

# ---- 2. 随机森林 ----
t0 = time.time()
rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=50,
                            n_jobs=-1, random_state=RANDOM, class_weight="balanced_subsample")
rf.fit(X_tr.fillna(-999), y_tr)
p = rf.predict_proba(X_va.fillna(-999))[:, 1]
metrics.append(dict(model="RandomForest", auc=roc_auc_score(y_va, p),
                    acc=accuracy_score(y_va, p > .5), f1=f1_score(y_va, p > .5),
                    prec=precision_score(y_va, p > .5), rec=recall_score(y_va, p > .5),
                    train_s=round(time.time() - t0, 1)))
preds_va["RandomForest"] = p

# ---- 3. LightGBM ----
t0 = time.time()
lgbm = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.05, num_leaves=63,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                          objective="binary", random_state=RANDOM, n_jobs=-1, verbose=-1)
lgbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
         callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)])
p = lgbm.predict_proba(X_va)[:, 1]
metrics.append(dict(model="LightGBM", auc=roc_auc_score(y_va, p),
                    acc=accuracy_score(y_va, p > .5), f1=f1_score(y_va, p > .5),
                    prec=precision_score(y_va, p > .5), rec=recall_score(y_va, p > .5),
                    train_s=round(time.time() - t0, 1)))
preds_va["LightGBM"] = p

# ---- 4. XGBoost ----
t0 = time.time()
xgbc = xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=6,
                         subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                         tree_method="hist", eval_metric="auc",
                         early_stopping_rounds=60, random_state=RANDOM, n_jobs=-1)
xgbc.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
p = xgbc.predict_proba(X_va)[:, 1]
metrics.append(dict(model="XGBoost", auc=roc_auc_score(y_va, p),
                    acc=accuracy_score(y_va, p > .5), f1=f1_score(y_va, p > .5),
                    prec=precision_score(y_va, p > .5), rec=recall_score(y_va, p > .5),
                    train_s=round(time.time() - t0, 1)))
preds_va["XGBoost"] = p

mdf = pd.DataFrame(metrics).sort_values("auc", ascending=False)
mdf.to_csv(f"{OUT}/model_metrics.csv", index=False)
print("\n模型对比:\n", mdf.to_string(index=False))

# ---- 图10：模型 AUC 对比 ----
plt.figure(figsize=(8, 4.5))
mm = mdf.sort_values("auc")
bars = plt.barh(mm["model"], mm["auc"], color=["#4C78A8", "#F58518", "#54A24B", "#E45756"][:len(mm)])
for b, v, s in zip(bars, mm["auc"], mm["train_s"]):
    plt.text(v + 0.002, b.get_y() + b.get_height()/2, f"{v:.4f}  ({s}s)",
             va="center", fontsize=9)
plt.xlim(0.5, 0.80); plt.xlabel("验证集 AUC")
plt.title("图10  四款模型违约预测性能对比（Hold-out 20%，16 万样本）", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig10_model_auc.png"); plt.close()

# ---- 特征重要性 ----
imp = pd.DataFrame({"feature": X.columns, "gain": lgbm.booster_.feature_importance("gain")})
imp = imp.sort_values("gain", ascending=False)
imp["pct"] = imp["gain"] / imp["gain"].sum() * 100
imp.to_csv(f"{OUT}/feature_importance.csv", index=False)
print("\nLightGBM Top15 特征:")
print(imp.head(15).to_string(index=False))

plt.figure(figsize=(8, 6))
top = imp.head(18).iloc[::-1]
plt.barh(top["feature"], top["pct"], color="#4C78A8")
plt.xlabel("信息增益占比 (%)")
plt.title("图11  LightGBM 特征重要性 Top18", fontsize=12)
plt.tight_layout(); plt.savefig(f"{FIG}/fig11_importance.png"); plt.close()

# ---- SHAP 可解释性 ----
try:
    import shap
    sample = X_va.sample(3000, random_state=RANDOM)
    exp = shap.TreeExplainer(lgbm)
    sv = exp.shap_values(sample)
    if isinstance(sv, list):
        sv = sv[1]
    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, sample, plot_type="bar", max_display=15, show=False)
    plt.title("图12  SHAP 全局特征贡献度（验证集 3000 样本）", fontsize=12)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig12_shap_bar.png"); plt.close()

    plt.figure(figsize=(9, 6.5))
    shap.summary_plot(sv, sample, max_display=15, show=False)
    plt.title("图13  SHAP 蜂群图：特征值高低对违约预测的影响方向", fontsize=12)
    plt.tight_layout(); plt.savefig(f"{FIG}/fig13_shap_beeswarm.png"); plt.close()
    print("SHAP 图已生成")
except Exception as e:
    print("SHAP 跳过:", e)

# ---- 5 折交叉验证（LightGBM 最佳模型稳健性）----
cv_scores = []
for k, (tri, vai) in enumerate(StratifiedKFold(5, shuffle=True, random_state=RANDOM).split(X, y)):
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                           subsample=0.8, colsample_bytree=0.8, objective="binary",
                           random_state=RANDOM, n_jobs=-1, verbose=-1)
    m.fit(X.iloc[tri], y[tri])
    cv_scores.append(roc_auc_score(y[vai], m.predict_proba(X.iloc[vai])[:, 1]))
    print(f"  fold{k+1} AUC={cv_scores[-1]:.4f}")
cv_res = dict(mean=round(float(np.mean(cv_scores)), 4), std=round(float(np.std(cv_scores)), 4),
              folds=[round(float(s), 4) for s in cv_scores])

# ---- 测试集预测与提交 ----
best = lgbm
p_test = best.predict_proba(X_test)[:, 1]
sub = pd.DataFrame({"id": te["id"].values, "isDefault": p_test})
sub.to_csv(os.path.join(BASE, "submission.csv"), index=False)
print("\n提交文件已生成:", sub.shape, "均值=%.4f" % p_test.mean())

summary = dict(metrics=mdf.to_dict("records"), cv_lightgbm=cv_res,
               top_features=imp.head(15).to_dict("records"),
               n_features=int(X.shape[1]), n_train=int(len(X_tr)))
with open(f"{OUT}/model_summary.json", "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("\n5折CV:", cv_res)
