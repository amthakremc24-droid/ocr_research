from huggingface_hub import HfApi
from datasets import load_dataset_builder
api = HfApi()

try:
    results = list(api.list_datasets(search="IAM", limit=30))
    print(f"Found {len(results)} results")
    for r in results:
        print(r.id)
except Exception as e:
    print(f"Error: {e}")


builder = load_dataset_builder("priyank-m/IAM_words_text_recognition")
print(builder.info.features)
print(builder.info.splits)