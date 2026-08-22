import pyarrow.parquet as pq
import fsspec
import time

print("Checking Parquet footers...")
fs = fsspec.filesystem("http")
for i in range(13):
    url = f"https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04d}.parquet"
    try:
        f = fs.open(url)
        meta = pq.read_metadata(f)
        
        # Find the column index for target_lang
        target_lang_idx = -1
        for idx in range(meta.num_columns):
            if meta.schema.names[idx] == 'target_lang':
                target_lang_idx = idx
                break
                
        if target_lang_idx != -1:
            # Check row groups
            found_ta = False
            for rg in range(meta.num_row_groups):
                col_meta = meta.row_group(rg).column(target_lang_idx)
                if col_meta.is_stats_set:
                    stats = col_meta.statistics
                    if stats.has_min_max:
                        # decode if bytes
                        min_val = stats.min if isinstance(stats.min, str) else stats.min.decode('utf-8')
                        max_val = stats.max if isinstance(stats.max, str) else stats.max.decode('utf-8')
                        if 'ta' >= min_val and 'ta' <= max_val:
                            found_ta = True
                            break
            if found_ta:
                print(f"FOUND 'ta' in {i:04d}.parquet!")
        f.close()
    except Exception as e:
        print(f"Error {i:04d}: {e}")
