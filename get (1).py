from datasets import load_dataset, concatenate_datasets
from tqdm import tqdm

langs = ["ru_ru", "en_us", "uz_uz","ru", "uz"]
repos = ["google/fleurs","google/fleurs", "google/fleurs", "fsicoli/common_voice_18_0", "fsicoli/common_voice_18_0"]
print("loading")

datasets_list = []
for idx in range(len(langs)):  # e.g. ["uz", "ru", "en"]
    ds = load_dataset(repos[idx], langs[idx], split="train", trust_remote_code=True, cache_dir="cache_dataset/", keep_in_memory=False)
    if "transcription" in ds.column_names and "sentence" not in ds.column_names:
        ds = ds.rename_column("transcription", "sentence")
    # Remove audio column to prevent accidental decoding
    ds = ds.remove_columns([col for col in ds.column_names if col != "sentence"])
    datasets_list.append(ds)

dataset = concatenate_datasets(datasets_list)
print("loaded!")

def save_text_corpus(dataset, output_path: str, text_column: str = "sentence", batch_size: int = 2000):
    with open(output_path, "w", encoding="utf-8") as f:
        for i in tqdm(range(0, len(dataset), batch_size), desc="Writing corpus"):
            batch = dataset[i:i + batch_size]
            for txt in batch[text_column]:
                f.write(txt.replace("\n", " ").strip() + "\n")

save_text_corpus(dataset, "corpus.txt", batch_size=2000)