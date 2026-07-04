
import pandas as pd
import torch

from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments
)

from datasets import Dataset


# -------------------------
# DEVICE
# -------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# -------------------------
# LOAD CSV
# -------------------------
# LOAD CSV
# -------------------------
df = pd.read_csv(
    "large_ocr_correction_dataset.csv"
)

print(df.head())


# -------------------------
# CREATE PROMPTS
# -------------------------
inputs = [
    f"fix OCR: {x}"
    for x in df["ocr_output"]
]

targets = [
    str(x)
    for x in df["ground_truth"]
]


# -------------------------
# LOAD TOKENIZER
# -------------------------
tokenizer = T5Tokenizer.from_pretrained(
    "t5-small"
)


# -------------------------
# TOKENIZATION
# -------------------------
def tokenize_function(example):

    model_inputs = tokenizer(
        example["input_text"],
        max_length=32,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        example["target_text"],
        max_length=32,
        truncation=True,
        padding="max_length"
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


# -------------------------
# DATASET
# -------------------------
dataset = Dataset.from_dict({

    "input_text": inputs,
    "target_text": targets

})

tokenized_dataset = dataset.map(
    tokenize_function
)


# -------------------------
# LOAD MODEL
# -------------------------
model = T5ForConditionalGeneration.from_pretrained(
    "t5-small"
).to(device)


# -------------------------
# TRAINING ARGS
# -------------------------
training_args = TrainingArguments(

    output_dir="./t5_ocr_refiner",

    per_device_train_batch_size=4,

    num_train_epochs=5,

    logging_steps=10,

    save_steps=100,

    learning_rate=3e-4,
    save_strategy="no",
    fp16=torch.cuda.is_available(),

    report_to="none"
)


# -------------------------
# TRAINER
# -------------------------
trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_dataset

)


# -------------------------
# TRAIN
# -------------------------
trainer.train()


# -------------------------
# SAVE MODEL
# -------------------------
trainer.save_model(
    "./t5_ocr_refiner"
)

tokenizer.save_pretrained(
    "./t5_ocr_refiner"
)

print("\nT5 OCR Refiner saved successfully.")

