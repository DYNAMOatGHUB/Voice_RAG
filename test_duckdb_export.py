import duckdb
import time

print("Starting DuckDB download for 5000 Tamil rows...")
start_time = time.time()
conn = duckdb.connect()
conn.execute("INSTALL httpfs; LOAD httpfs;")

urls = [f"https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04d}.parquet" for i in range(13)]
url_list_str = "[" + ",".join([f"'{u}'" for u in urls]) + "]"

query = f"COPY (SELECT * FROM read_parquet({url_list_str}) WHERE target_lang = 'ta' LIMIT 5000) TO 'tamil_subset_test.parquet' (FORMAT 'parquet')"
conn.execute(query)

print(f"Done in {time.time() - start_time:.2f} seconds!")
