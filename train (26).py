### shit to run this you should install torchaudio==2.8.0 and sox and PySoundFile
### old stupid dependecies brothers!!!

from datasets import load_dataset, concatenate_datasets
from huggingface_hub import login
from datasets import Audio

langs = ["ru_ru", "en_us", "uz_uz", "uz", "ru"]
repos = ["google/fleurs","google/fleurs", "google/fleurs", "fsicoli/common_voice_18_0", "fsicoli/common_voice_18_0"]
print("loading")
datasets_list = []
for idx in range(len(langs)):  # e.g. ["uz", "ru", "en"]
    ds = load_dataset(repos[idx], langs[idx], split="train", trust_remote_code=True, cache_dir="cache_dataset/")
    if "transcription" in ds.column_names and "sentence" not in ds.column_names:
        ds = ds.rename_column("transcription", "sentence")
    datasets_list.append(ds)

dataset = concatenate_datasets(datasets_list)
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
print("loaded!")
## make vocab
import sentencepiece as spm
import os
from pathlib import Path

from tqdm import tqdm

import os

if os.path.exists("my_sp.model"):
    print("file with vocab exists!")
else:
    print("it do not exist")
    def save_text_corpus(dataset, output_path: str, text_column: str = "sentence", batch_size: int = 1000):
        with open(output_path, "w", encoding="utf-8") as f:
            # Use batching to avoid loading all at once
            for i in tqdm(range(0, len(dataset), batch_size), desc="Writing corpus"):
                batch = dataset[i:i + batch_size]
                for txt in batch[text_column]:
                    f.write(txt.replace("\n", " ").strip() + "\n")
    
    save_text_corpus(dataset, "corpus.txt", batch_size=2000)
    
    spm.SentencePieceTrainer.train(
        input="corpus.txt",
        model_prefix="my_sp",
        vocab_size=32000, 
        character_coverage=0.999,
        model_type="char",
        pad_id=0,     
        unk_id=1,  
        bos_id=2,      
        eos_id=3,         
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
    )

from transformers import SpeechT5Tokenizer

tokenizer = SpeechT5Tokenizer(
    vocab_file="my_sp.model",
    unk_token="<unk>",
    bos_token="<s>",
    eos_token="</s>",
    pad_token="<pad>"
)

from transformers import SpeechT5Processor, SpeechT5FeatureExtractor

feature_extractor = SpeechT5FeatureExtractor.from_pretrained("microsoft/speecht5_tts")
processor = SpeechT5Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
processor.save_pretrained("my_speecht5_multilang")

## ebed speakers func
import os
import torch
from speechbrain.pretrained import EncoderClassifier
from typing import Iterable
spk_model_name = "speechbrain/spkrec-xvect-voxceleb"

device = "cuda" if torch.cuda.is_available() else "cpu"
speaker_model = EncoderClassifier.from_hparams(
    source=spk_model_name,
    run_opts={"device": device},
    savedir=os.path.join("/tmp", spk_model_name),
)

import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence

def create_speaker_embedding(waveform):
    with torch.no_grad():
        speaker_embeddings = speaker_model.encode_batch(torch.tensor(waveform))
        speaker_embeddings = torch.nn.functional.normalize(speaker_embeddings, dim=2)
        speaker_embeddings = speaker_embeddings.squeeze().cpu().numpy()
    return speaker_embeddings


def prepare_dataset(example):
    audio = example["audio"]

    example = processor(
        text=example["sentence"],
        audio_target=audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_attention_mask=False,
    )

    # strip off the batch dimension
    example["labels"] = example["labels"][0]

    # use SpeechBrain to obtain x-vector
    example["speaker_embeddings"] = create_speaker_embedding(audio["array"])

    return example

dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)

def is_not_too_long(input_ids):
    input_length = len(input_ids)
    return input_length < 400


dataset = dataset.filter(is_not_too_long, input_columns=["input_ids"])
print(len(dataset))

dataset = dataset.train_test_split(test_size=0.05)

from dataclasses import dataclass
from typing import Any, Dict, List, Union


@dataclass
class TTSDataCollatorWithPadding:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_ids = [{"input_ids": feature["input_ids"]} for feature in features]
        label_features = [{"input_values": feature["labels"]} for feature in features]
        speaker_features = [feature["speaker_embeddings"] for feature in features]

        # collate the inputs and targets into a batch
        batch = processor.pad(
            input_ids=input_ids, labels=label_features, return_tensors="pt"
        )

        # replace padding with -100 to ignore loss correctly
        batch["labels"] = batch["labels"].masked_fill(
            batch.decoder_attention_mask.unsqueeze(-1).ne(1), -100
        )

        # not used during fine-tuning
        del batch["decoder_attention_mask"]

        # round down target lengths to multiple of reduction factor
        if model.config.reduction_factor > 1:
            target_lengths = torch.tensor(
                [len(feature["input_values"]) for feature in label_features]
            )
            target_lengths = target_lengths.new(
                [
                    length - length % model.config.reduction_factor
                    for length in target_lengths
                ]
            )
            max_length = max(target_lengths)
            batch["labels"] = batch["labels"][:, :max_length]

        # also add in the speaker embeddings
        batch["speaker_embeddings"] = torch.tensor(speaker_features)

        return batch

data_collator = TTSDataCollatorWithPadding(processor=processor)

### model init
from transformers import SpeechT5ForTextToSpeech

model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
model.resize_token_embeddings(len(tokenizer)) 

from functools import partial

model.config.use_cache = False

model.generate = partial(model.generate, use_cache=True)

### training args
from transformers import Seq2SeqTrainingArguments


training_args = Seq2SeqTrainingArguments(
    output_dir="weights/",  
    per_device_train_batch_size=16,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    warmup_steps=1000,
    max_steps=50000,
    gradient_checkpointing=True,
    bf16=True,
    evaluation_strategy="steps",
    per_device_eval_batch_size=8,
    save_steps=1000,
    eval_steps=1000,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    greater_is_better=False,
    label_names=["labels"],
    push_to_hub=False,
    max_grad_norm=1.0,
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    remove_unused_columns=False
)


from transformers import Seq2SeqTrainer

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    tokenizer=processor,
)

## training
trainer.train() 