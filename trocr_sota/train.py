import os
import time
import random
import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    get_cosine_schedule_with_warmup
)

from torch.cuda.amp import (
    autocast,
    GradScaler
)

from dataset import LMDBDataset

from config import *


# =====================================================
# SEED
# =====================================================
def seed_everything(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


seed_everything()


# =====================================================
# DEVICE
# =====================================================
device = DEVICE

print("Using device:", device)


# =====================================================
# SAVE DIR
# =====================================================
timestamp = time.strftime(
    "%Y%m%d_%H%M%S"
)

save_dir = os.path.join(
    EXPERIMENT_DIR,
    f"run_{timestamp}"
)

os.makedirs(
    save_dir,
    exist_ok=True
)

print(f"\nSaving to:\n{save_dir}")


# =====================================================
# PROCESSOR
# =====================================================
processor = TrOCRProcessor.from_pretrained(
    MODEL_NAME
)


# =====================================================
# DATASET
# =====================================================
train_dataset = LMDBDataset(
    TRAIN_PATH,
    processor=processor,
    max_target_length=MAX_TARGET_LENGTH
)

valid_dataset = LMDBDataset(
    VALID_PATH,
    processor=processor,
    max_target_length=MAX_TARGET_LENGTH
)


# =====================================================
# COLLATE
# =====================================================
def collate_fn(batch):

    pixel_values = torch.stack([
        item["pixel_values"]
        for item in batch
    ])

    labels = torch.tensor([
        item["labels"]
        for item in batch
    ])

    texts = [
        item["text"]
        for item in batch
    ]

    return {
        "pixel_values": pixel_values,
        "labels": labels,
        "texts": texts
    }


# =====================================================
# LOADERS
# =====================================================
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn,
    pin_memory=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn,
    pin_memory=True
)

print(
    f"\nTrain Samples: {len(train_dataset)}"
)

print(
    f"Valid Samples: {len(valid_dataset)}"
)


# =====================================================
# MODEL
# =====================================================
model = (
    VisionEncoderDecoderModel
    .from_pretrained(MODEL_NAME)
)

model.to(device)

model.config.decoder_start_token_id = (
    processor.tokenizer.cls_token_id
)

model.config.pad_token_id = (
    processor.tokenizer.pad_token_id
)

model.config.eos_token_id = (
    processor.tokenizer.sep_token_id
)

model.config.vocab_size = (
    model.config.decoder.vocab_size
)

model.config.max_length = 64

model.config.early_stopping = True

model.config.no_repeat_ngram_size = 3

model.config.length_penalty = 2.0

model.config.num_beams = 5


# =====================================================
# FREEZE ENCODER INITIALLY
# =====================================================
for param in model.encoder.parameters():

    param.requires_grad = False


# =====================================================
# OPTIMIZER
# =====================================================
optimizer = torch.optim.AdamW(

    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),

    lr=1e-5,

    weight_decay=1e-4
)


# =====================================================
# SCHEDULER
# =====================================================
total_steps = (
    len(train_loader) * EPOCHS
)

scheduler = (
    get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_steps * 0.1
        ),
        num_training_steps=total_steps
    )
)


# =====================================================
# AMP
# =====================================================
scaler = GradScaler()


# =====================================================
# BEST
# =====================================================
best_war = 0.0

patience = 0

max_patience = 10


# =====================================================
# LEVENSHTEIN
# =====================================================
def levenshtein_distance(s1, s2):

    m = len(s1)

    n = len(s2)

    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m+1):

        dp[i][0] = i

    for j in range(n+1):

        dp[0][j] = j

    for i in range(1, m+1):

        for j in range(1, n+1):

            if s1[i-1] == s2[j-1]:

                cost = 0

            else:

                cost = 1

            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )

    return dp[m][n]


# =====================================================
# TRAIN LOOP
# =====================================================
for epoch in range(EPOCHS):

    # =================================================
    # UNFREEZE AFTER 3 EPOCHS
    # =================================================
    if epoch == 3:

        print("\nUnfreezing encoder...\n")

        for param in model.encoder.parameters():

            param.requires_grad = True

        # IMPORTANT:
        # recreate optimizer after unfreezing
        optimizer = torch.optim.AdamW(

            model.parameters(),

            lr=5e-6,

            weight_decay=1e-4
        )

    # =================================================
    # TRAIN
    # =================================================
    model.train()

    total_loss = 0

    for batch_idx, batch in enumerate(train_loader):

        pixel_values = (
            batch["pixel_values"]
            .to(device)
        )

        labels = (
            batch["labels"]
            .to(device)
        )

        optimizer.zero_grad()

        with autocast():

            outputs = model(
                pixel_values=pixel_values,
                labels=labels
            )

            loss = outputs.loss

        scaler.scale(loss).backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)

        scaler.update()

        scheduler.step()

        total_loss += loss.item()

        if batch_idx % 50 == 0:

            current_lr = (
                optimizer.param_groups[0]['lr']
            )

            print(
                f"Epoch [{epoch+1}/{EPOCHS}] "
                f"Batch [{batch_idx}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f} "
                f"LR: {current_lr:.8f}"
            )

    avg_train_loss = (
        total_loss / len(train_loader)
    )

    print(
        f"\nTrain Loss: {avg_train_loss:.4f}"
    )

    # =================================================
    # VALIDATION
    # =================================================
    model.eval()

    total_words = 0

    correct_words = 0

    total_chars = 0

    correct_chars = 0

    sample_print_count = 0

    with torch.no_grad():

        for batch in valid_loader:

            pixel_values = (
                batch["pixel_values"]
                .to(device)
            )

            texts = batch["texts"]

            generated_ids = model.generate(
                pixel_values,
                max_length=64,
                num_beams=5,
                early_stopping=True
            )

            preds = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )

            for gt, pred in zip(
                texts,
                preds
            ):

                gt = gt.strip().lower()

                pred = pred.strip().lower()

                total_words += 1

                if gt == pred:

                    correct_words += 1

                min_len = min(
                    len(gt),
                    len(pred)
                )

                char_correct = 0

                for i in range(min_len):

                    if gt[i] == pred[i]:

                        char_correct += 1

                correct_chars += char_correct

                total_chars += len(gt)

                # =====================================
                # SAMPLE PRINTS
                # =====================================
                if sample_print_count < 10:

                    print("\nGT   :", gt)

                    print("PRED :", pred)

                    print("-" * 50)

                    sample_print_count += 1

    # =================================================
    # METRICS
    # =================================================
    war = (
        100 * correct_words / total_words
    )

    car = (
        100 * correct_chars / total_chars
    )

    print(
        f"\nValidation CAR: {car:.2f}%"
    )

    print(
        f"Validation WAR: {war:.2f}%"
    )

    # =================================================
    # SAVE BEST
    # =================================================
    if war > best_war:

        best_war = war

        patience = 0

        model.save_pretrained(save_dir)

        processor.save_pretrained(save_dir)

        print(
            f"\nBest model updated "
            f"(WAR: {war:.2f}%)"
        )

    else:

        patience += 1

        print(
            f"\nNo improvement: "
            f"{patience}/{max_patience}"
        )

    # =================================================
    # EARLY STOPPING
    # =================================================
    if patience >= max_patience:

        print("\nEarly stopping triggered.")

        break


print(
    f"\nTraining completed.\n"
    f"Best WAR: {best_war:.2f}%"
)