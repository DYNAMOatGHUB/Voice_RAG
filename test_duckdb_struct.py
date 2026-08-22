import duckdb
conn = duckdb.connect()
conn.execute("INSTALL httpfs; LOAD httpfs;")
df = conn.execute("SELECT * FROM 'https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/refs%2Fconvert%2Fparquet/default/train/0011.parquet' LIMIT 1").df()
row = df.to_dict('records')[0]
print(row.keys())
print(type(row.get('passages')))
print(row.get('passages').keys())
