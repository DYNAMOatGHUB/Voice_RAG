from huggingface_hub import hf_hub_download
import pandas as pd

for i in range(13):
    try:
        print(f"Checking {i:04d}.parquet...")
        file_path = hf_hub_download(repo_id='ai4bharat/MSMARCO-XI', filename=f'default/train/{i:04d}.parquet', repo_type='dataset', revision='refs/convert/parquet')
        df = pd.read_parquet(file_path, columns=['target_lang'])
        count = len(df[df['target_lang'] == 'ta'])
        if count > 0:
            print(f"FOUND IT: {i:04d}.parquet has {count} Tamil rows")
    except Exception as e:
        pass
