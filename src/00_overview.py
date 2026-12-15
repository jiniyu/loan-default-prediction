# -*- coding: utf-8 -*-
"""
00_overview.py  数据资产盘点与质量体检
输出：out/overview.json、out/field_profile.csv、out/data_preview.csv
"""
import os, json, hashlib
import duckdb, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "out")
os.makedirs(OUT, exist_ok=True)

files = ["train.csv", "testA.csv", "sample_submit.csv"]
assets = []
for f in files:
    p = os.path.join(DATA, f)
    sz = os.path.getsize(p)
    with open(p, "rb") as fh:
        head = fh.read(1 << 20)
    assets.append(dict(file=f, bytes=sz, MB=round(sz / 1024 / 1024, 2),
                       md5_head16=hashlib.md5(head).hexdigest()[:16]))

con = duckdb.connect()
for f in ["train.csv", "testA.csv"]:
    n = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{os.path.join(DATA,f)}')").fetchone()[0]
    for a in assets:
        if a["file"] == f:
            a["rows"] = n
print("资产清单:")
print(pd.DataFrame(assets).to_string(index=False))

# ---- 字段体检（全量） ----
train_path = os.path.join(DATA, "train.csv")
df = con.execute(f"SELECT * FROM read_csv_auto('{train_path}')").fetchdf()
print("\n训练集形状:", df.shape)

prof = []
n = len(df)
for c in df.columns:
    s = df[c]
    miss = int(s.isna().sum())
    prof.append(dict(
        field=c,
        dtype=str(s.dtype),
        missing=miss,
        missing_rate=round(miss / n * 100, 2),
        nunique=int(s.nunique(dropna=True)),
        sample=str(s.dropna().iloc[0])[:30] if miss < n else ""
    ))
prof_df = pd.DataFrame(prof)
prof_df.to_csv(os.path.join(OUT, "field_profile.csv"), index=False)
print("\n缺失率 TOP15:")
print(prof_df.sort_values("missing", ascending=False).head(15).to_string(index=False))

# ---- 目标变量 ----
y = df["isDefault"].value_counts().sort_index()
print("\n目标变量 isDefault 分布:")
print(y.to_string())
print("违约率: %.4f%%" % (y.get(1, 0) / n * 100))

summary = dict(
    assets=assets,
    train_shape=list(df.shape),
    testA_rows=assets[1].get("rows"),
    default_rate=round(float(y.get(1, 0)) / n * 100, 4),
    n_missing_fields=int((prof_df.missing > 0).sum()),
    top_missing=prof_df.sort_values("missing", ascending=False)
                    .head(10)[["field", "missing", "missing_rate"]].to_dict("records"),
)
with open(os.path.join(OUT, "overview.json"), "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# ---- 数据预览（前 8 行，12 个关键字段） ----
preview_cols = ["id", "loanAmnt", "term", "interestRate", "grade", "subGrade",
                "employmentLength", "homeOwnership", "annualIncome", "dti",
                "ficoRangeLow", "purpose", "issueDate", "isDefault"]
df[preview_cols].head(8).to_csv(os.path.join(OUT, "data_preview.csv"), index=False)
print("\n预览已保存:", preview_cols)
print(df[preview_cols].head(5).to_string(index=False))
