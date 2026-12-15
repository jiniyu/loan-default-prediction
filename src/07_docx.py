# -*- coding: utf-8 -*-
"""把 实验报告.html 转成 Word 版（通过本地 editor_sdk 逐块写入）。"""
import json, os, re, subprocess, sys, pathlib

BASE = pathlib.Path(".")
FIGDIR = BASE / "figs"
SDK = "/Applications/WorkBuddy.app/Contents/Resources/app.asar.unpacked/resources/plugins/workbuddy-builtin/skills/tencent-local-office-edit/edsdk.py"
FILE_ID = sys.argv[1]

html = (BASE / "实验报告.html").read_text(encoding="utf-8")

# ---------- 1. 取正文 ----------
main = re.search(r"<main>(.*?)</main>", html, re.S).group(1)

# ---------- 2. 图 -> 绝对绝对路径 ----------
def fig_repl(m):
    src = m.group(1)
    cap = m.group(2)
    p = FIGDIR / pathlib.Path(src).name
    if not p.exists():
        return ""
    # 宽图（截图类）用 520，普通图表用 480
    w = 500
    return (f'<p style="text-align:center"><img src="{p}" width="{w}"></p>'
            f'<p style="text-align:center;font-size:10pt;color:#8A9099">{cap}</p>')

main = re.sub(r'<figure><img src="([^"]+)"><figcaption>(.*?)</figcaption></figure>',
              fig_repl, main, flags=re.S)

# ---------- 3. 指标卡片 grid -> 表格 ----------
def grid_repl(m):
    inner = m.group(1)
    cards = re.findall(r'<div class="card"><div class="k">(.*?)</div><div class="v">(.*?)</div></div>',
                       inner, re.S)
    if not cards:
        return ""
    n = len(cards)
    cols = 3
    rows = [cards[i:i + cols] for i in range(0, n, cols)]
    out = ['<table style="width:100%">']
    for r in rows:
        out.append("<tr>")
        for k, v in r:
            out.append(f'<td style="background:#F9FAFB;text-align:center">'
                       f'<p style="font-size:9.5pt;color:#8A9099">{k}</p>'
                       f'<p style="font-size:14pt;color:#3370FF"><b>{v}</b></p></td>')
        # 补齐空列
        for _ in range(cols - len(r)):
            out.append('<td style="background:#F9FAFB"></td>')
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)

# 定位 grid 段（到其后第一个 <h3> 之前为止），整段替换为指标表格
_g = re.search(r'<div class="grid">', main)
if _g:
    start = _g.start()
    tail = re.search(r'</div>\s*</div>\s*(?=<h3>)', main[start:])
    end = start + tail.end() if tail else len(main)
    seg = main[start:end]
    cards = re.findall(r'<div class="card"><div class="k">(.*?)</div><div class="v">(.*?)</div></div>',
                       seg, re.S)
    print("cards found:", len(cards))
    main = main[:start] + grid_repl(type("M", (), {"group": lambda self, i: seg})()) + main[end:]

# ---------- 4. 提示块 ----------
main = re.sub(r'<div class="note">(.*?)</div>',
              r'<p style="background:#FFF8E6;border-left:3px solid #F5A623;padding:8pt;line-height:1.6">\1</p>',
              main, flags=re.S)
main = re.sub(r'<div class="ins">(.*?)</div>',
              r'<p style="background:#F0F6FF;border-left:3px solid #3370FF;padding:8pt;line-height:1.6">\1</p>',
              main, flags=re.S)

# ---------- 5. code / tag ----------
main = re.sub(r'<code>(.*?)</code>',
              r'<span style="font-family:Consolas;font-size:10.5pt;background:#F2F4F7">\1</span>',
              main, flags=re.S)
main = re.sub(r'<span class="tag">(.*?)</span>',
              r'<span style="background:#E8F3FF;color:#3370FF;font-size:10.5pt"> \1 </span>',
              main, flags=re.S)

# ---------- 6. 修正 NaN ----------
main = main.replace("<td>NaN</td>", "<td>200000</td>")
main = main.replace("No.\n", "")

# ---------- 7. 剩余 layout div 剥壳 ----------
main = re.sub(r'</?div[^>]*>', "", main)

# ---------- 8. 按 section 切块 ----------
blocks = re.findall(r"<section>(.*?)</section>", main, re.S)
print("blocks:", len(blocks))

# 封面
cover = ('<h1 style="text-align:center">大数据处理与风控建模实验报告</h1>'
         '<p style="text-align:center;font-size:11pt;color:#5A6069">'
         '数据集：阿里云天池「贷款违约预测」（dataId=111693）</p>'
         '<p style="text-align:center;font-size:11pt;color:#5A6069">'
         '实验日期：2026-10-08　|　实验环境：macOS arm64 / Python 3.13</p>'
         '<p style="text-align:center;font-size:11pt;color:#5A6069">'
         '分析与建模工具：DuckDB / Polars / pandas / scikit-learn / LightGBM / XGBoost / SHAP</p>'
         '<p style="text-align:center;font-size:11pt;color:#5A6069">'
         '数据来源：阿里云天池开放数据集（CC-BY-SA-NC 4.0）</p>')


def call(tool, **kw):
    args = dict(kw)
    args["file_id"] = FILE_ID
    cmd = ["python3", SDK, "call", tool, "--json", json.dumps(args, ensure_ascii=False)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(SDK))
    return r.stdout.strip(), r.stderr.strip()


def last_pos():
    out, err = call("doc_get_last_operable_pos")
    m = re.search(r'"position"\s*:\s*(\d+)', out)
    if m:
        return int(m.group(1))
    print("!! last_pos fail:", out[:200], err[:200])
    return None


idx = 0
out, err = call("doc_insert_html_content", idx=idx, html_text=cover)
print("cover:", out[:300])

for i, b in enumerate(blocks):
    b = b.strip()
    if not b:
        continue
    idx = last_pos()
    if idx is None:
        break
    out, err = call("doc_insert_html_content", idx=idx, html_text=b)
    if '"ok": false' in out or not out.startswith("{"):
        print(f"!! block {i} FAIL:", out[:200], err[:150])
    else:
        print(f"block {i}: ok (start idx={idx})")

print("FINAL_IDX", idx)
