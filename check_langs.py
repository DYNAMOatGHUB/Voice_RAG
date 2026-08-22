import duckdb
conn = duckdb.connect()
conn.execute("INSTALL httpfs; LOAD httpfs;")
df = conn.execute("SELECT DISTINCT target_lang FROM 'https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/refs%2Fconvert%2Fparquet/default/train/0011.parquet'").df()
print("target_lang in 0011.parquet:")
print(df)
