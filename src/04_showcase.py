# -*- coding: utf-8 -*-
"""
04_showcase.py  生成「下载后的数据集」展示页（用于截图存档）
输出：report_dataset_showcase.html
"""
import os, json, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "out")

ov = json.load(open(os.path.join(OUT, "overview.json")))
prof = pd.read_csv(os.path.join(OUT, "field_profile.csv"))
prev = pd.read_csv(os.path.join(OUT, "data_preview.csv"))

files_df = pd.DataFrame(ov["assets"])
files_df["rows"] = files_df["rows"].apply(lambda v: "—" if pd.isna(v) else f"{int(v):,}")

DESC = {
 "id":"贷款清单唯一信用证标识","loanAmnt":"贷款金额","term":"贷款期限（年）","interestRate":"贷款利率",
 "installment":"分期付款金额","grade":"贷款等级（A–G）","subGrade":"贷款等级之子级",
 "employmentTitle":"就业职称（脱敏）","employmentLength":"就业年限","homeOwnership":"房屋所有权状况",
 "annualIncome":"年收入","verificationStatus":"收入验证状态","issueDate":"贷款发放月份",
 "purpose":"贷款用途类别","postCode":"邮编前3位（脱敏）","regionCode":"地区编码（脱敏）",
 "dti":"债务收入比","delinquency_2years":"近2年逾期30天以上事件数","ficoRangeLow":"FICO 下限",
 "ficoRangeHigh":"FICO 上限","openAcc":"未结信用额度数","pubRec":"贬损公共记录数",
 "pubRecBankruptcies":"公开破产记录数","revolBal":"信贷周转余额","revolUtil":"循环额度利用率",
 "totalAcc":"信用额度总数","initialListStatus":"初始列表状态","applicationType":"申请类型",
 "earliesCreditLine":"最早信用额度开立月份","title":"贷款名称（脱敏）","policyCode":"策略代码",
 "isDefault":"是否违约（目标变量）",
}
for i in range(15):
    DESC[f"n{i}"] = f"匿名行为计数特征 n{i}"

prof["含义"] = prof["field"].map(lambda x: DESC.get(x, "匿名/脱敏特征"))
prof["缺失率"] = prof["missing_rate"].apply(lambda v: f"{v:.2f}%")
prof["唯一值"] = prof["nunique"].apply(lambda v: f"{v:,}")
prof["示例值"] = prof["sample"].astype(str).str.slice(0, 22)
show = prof[["field", "含义", "dtype", "缺失率", "唯一值", "示例值"]].rename(
    columns={"field": "字段名", "dtype": "类型"})

css = """
body{font-family:-apple-system,'PingFang SC','Helvetica Neue',sans-serif;margin:0;padding:32px 40px;
 background:#f7f8fa;color:#1f2329}
h1{font-size:22px;margin:0 0 4px}.sub{color:#8a9099;font-size:13px;margin-bottom:24px}
.card{background:#fff;border:1px solid #e6e8eb;border-radius:10px;padding:18px 22px;margin-bottom:18px}
h2{font-size:16px;margin:0 0 12px;padding-left:9px;border-left:3px solid #3370ff}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th{background:#f2f4f7;text-align:left;padding:7px 9px;border-bottom:1px solid #e6e8eb;white-space:nowrap}
td{padding:6px 9px;border-bottom:1px solid #f0f1f3;font-variant-numeric:tabular-nums}
tr:hover td{background:#fafbfc}
.kv{display:flex;gap:26px;flex-wrap:wrap;margin-bottom:6px}
.kv div{font-size:13px;color:#5f6672}.kv b{color:#1f2329;font-size:15px}
.tag{display:inline-block;background:#e8f3ff;color:#3370ff;border-radius:4px;padding:1px 7px;font-size:12px;margin-right:6px}
.src{font-size:12px;color:#8a9099;margin-top:8px}
"""

html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>天池「贷款违约预测」数据集 · 下载内容展示</title><style>{css}</style></head><body>
<h1>下载后的数据集：贷款违约预测（天池 dataId=111693）</h1>
<div class="sub">来源：阿里云天池开放数据集 · 协议 CC-BY-SA-NC 4.0 · 下载时间 2026-10-08</div>

<div class="card">
<h2>一、文件清单（已下载至本地 data/ 目录）</h2>
{files_df[['file','MB','rows','md5_head16']].rename(columns={'file':'文件名','MB':'大小(MB)','rows':'行数','md5_head16':'MD5(前16位)'}).to_html(index=False,escape=False)}
<div class="src">train.csv 为 80 万条带标签训练样本；testA.csv 为 20 万条无标签测试样本；sample_submit.csv 为提交样例。</div>
</div>

<div class="card">
<h2>二、数据规模与质量概览</h2>
<div class="kv">
<div>训练集规模：<b>800,000 行 × 47 列</b></div>
<div>测试集规模：<b>200,000 行 × 46 列</b></div>
<div>违约率：<b>{ov['default_rate']}%</b></div>
<div>存在缺失的字段：<b>{ov['n_missing_fields']} / 47</b></div>
</div>
<div style="margin-top:10px">
<span class="tag">二分类监督学习</span><span class="tag">信贷风控</span>
<span class="tag">47 维特征</span><span class="tag">15 列匿名特征 n0–n14</span>
<span class="tag">含脱敏字段</span>
</div>
</div>

<div class="card">
<h2>三、数据预览（train.csv 前 8 行 · 14 个关键字段）</h2>
{prev.to_html(index=False,escape=False)}
</div>

<div class="card">
<h2>四、字段字典（全 47 列）</h2>
{show.to_html(index=False,escape=False)}
</div>
</body></html>"""

p = os.path.join(BASE, "report_dataset_showcase.html")
open(p, "w", encoding="utf-8").write(html)
print("已生成:", p, os.path.getsize(p), "bytes")
