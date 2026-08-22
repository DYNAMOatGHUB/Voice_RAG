import duckdb
conn = duckdb.connect()
conn.execute("INSTALL httpfs; LOAD httpfs;")
for i in range(13):
    url = f"https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04d}.parquet"
    try:
        df = conn.execute(f"SELECT COUNT(*) as c FROM '{url}' WHERE target_lang = 'ta'").df()
        count = df['c'][0]
        print(f"{i:04d}.parquet has {count} Tamil rows")
    except Exception as e:
        print(f"Error on {i:04d}: {e}")
