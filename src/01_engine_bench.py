# -*- coding: utf-8 -*-
"""
01_engine_bench.py
多款数据处理引擎横向对比：pandas / Polars / DuckDB
任务：读取同一份 train.csv（166.77MB），统计行数、列数、内存占用与耗时。
输出：out/engine_bench.csv
"""
import os, time, json, tracemalloc, sys

DATA = os.environ.get("LOAN_TRAIN", "data/train.csv")
OUT = "out"
os.makedirs(OUT, exist_ok=True)
NROWS = None  # None 表示全量

results = []


def timed(name, fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    obj = fn()
    dt = time.perf_counter() - t0
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results.append(dict(engine=name, seconds=round(dt, 3),
                        peak_mem_MB=round(peak / 1024 / 1024, 1)))
    print(f"[{name}] {dt:.2f}s  peak={peak/1024/1024:.0f}MB")
    return obj


def use_pandas():
    import pandas as pd
    df = pd.read_csv(DATA, nrows=NROWS)
    info = dict(rows=len(df), cols=df.shape[1], bytes=int(df.memory_usage(deep=True).sum()))
    return df, info


def use_polars():
    import polars as pl
    df = pl.read_csv(DATA, n_rows=NROWS, infer_schema_length=10000)
    info = dict(rows=df.height, cols=df.width, bytes=int(df.estimated_size()))
    return df, info


def use_duckdb():
    import duckdb
    con = duckdb.connect()
    q = f"SELECT * FROM read_csv_auto('{DATA}')"
    if NROWS:
        q += f" LIMIT {NROWS}"
    df = con.execute(q).fetchdf()
    info = dict(rows=len(df), cols=df.shape[1], bytes=int(df.memory_usage(deep=True).sum()))
    return df, info


pdf, pinfo = timed("pandas", use_pandas)
pldf, plinfo = timed("polars", use_polars)
dudf, duinfo = timed("duckdb", use_duckdb)

for r, info in zip(results, [pinfo, plinfo, duinfo]):
    r.update(info)

# 一致性校验
same_shape = (pinfo["rows"] == plinfo["rows"] == duinfo["rows"])
print("三引擎行数一致:", same_shape, "| 行数 =", pinfo["rows"], "| 列数 =", pinfo["cols"])

import pandas as pd
pd.DataFrame(results).to_csv(f"{OUT}/engine_bench.csv", index=False)
print(pd.DataFrame(results).to_string(index=False))
