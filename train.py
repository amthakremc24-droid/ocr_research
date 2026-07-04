# =====================================================
# IMPORTS
# =====================================================
import os
import csv
import random
import argparse
import numpy as np

from datetime import datetime

import torch
import torch.nn as nn

from torch.cuda.amp import (
    autocast,
    GradScaler
)

from torch.utils.data import DataLoader

from dataset.lmdb_dataset import LMDBDataset

from dataset.transforms import (
    train_transform,
    valid_transform
)

from dataset.collate_fn import OCRCollateFn

from models.ocr_model import OCRModel

from utils.tokenizer import Tokenizer
from utils.ctc_decode import CTCGreedyDecoder


# =====================================================
# CLI ARGS
# =====================================================
parser = argparse.ArgumentParser()

parser.add_argument(
    "--resume",
    action="store_true",
    help="Resume from the last checkpoint instead of starting fresh."
)

parser.add_argument(
    "--resume_path",
    type=str,
    default=None,
    help=(
        "Explicit path to a last_checkpoint.pth to resume from. "
        "If --resume is passed without this, the script auto-finds "
        "the most recently modified run_* folder under "
        "experiments/convnext_hybrid_final/ and uses its "
        "last_checkpoint.pth."
    )
)

# =====================================================
# FINE-TUNE FLAG
# Loads ONLY model weights from a best_model.pth and starts
# a FRESH optimizer/scheduler/early-stop — different from
# --resume, which restores full training state including a
# possibly-already-plateaued scheduler/early-stop counter.
# =====================================================
parser.add_argument(
    "--finetune_from",
    type=str,
    default=None,
    help="Path to a best_model.pth to load weights from for a fresh fine-tune phase (new optimizer/scheduler/early-stop, not a resume)."
)

# =====================================================
# TIER 2 FLAGS — each independently toggleable so you can
# disable just one without touching code, then resume.
# =====================================================
parser.add_argument(
    "--backbone_lr",
    type=float,
    default=1e-5,
    help="LR for backbone params (differential LR). Set equal to --head_lr to disable differential LR."
)

parser.add_argument(
    "--head_lr",
    type=float,
    default=5e-5,
    help="LR for all non-backbone params."
)

parser.add_argument(
    "--disable_entropy_reg",
    action="store_true",
    help="Turn off CTC blank-confidence regularization (on by default)."
)

parser.add_argument(
    "--entropy_reg_weight",
    type=float,
    default=0.02,
    help="Weight for the blank-confidence penalty term. Roadmap suggested range: 0.01-0.05."
)

parser.add_argument(
    "--num_epochs",
    type=int,
    default=300,
    help="Max epochs for this run. Lower this for a bounded overnight fine-tune (e.g. 40)."
)

parser.add_argument(
    "--early_stop_patience",
    type=int,
    default=25,
    help="Epochs with no improvement before stopping."
)

args = parser.parse_args()


# =====================================================
# TF32
# =====================================================
torch.backends.cuda.matmul.allow_tf32 = True

torch.backends.cudnn.allow_tf32 = True


# =====================================================
# EMA
# =====================================================
class EMA:

    def __init__(
        self,
        model,
        decay=0.999
    ):

        self.model = model

        self.decay = decay

        self.shadow = {}

        self.backup = {}

        for name, param in model.named_parameters():

            if param.requires_grad:

                self.shadow[name] = (
                    param.data.clone()
                )

    def update(self):

        for name, param in self.model.named_parameters():

            if param.requires_grad:

                if name not in self.shadow:

                    self.shadow[name] = (
                        param.data.clone()
                    )

                new_average = (
                    (1.0 - self.decay)
                    * param.data
                    +
                    self.decay
                    * self.shadow[name]
                )

                self.shadow[name] = (
                    new_average.clone()
                )

    def apply_shadow(self):

        for name, param in self.model.named_parameters():

            if param.requires_grad:

                self.backup[name] = (
                    param.data.clone()
                )

                param.data = (
                    self.shadow[name]
                )

    def restore(self):

        for name, param in self.model.named_parameters():

            if param.requires_grad:

                param.data = (
                    self.backup[name]
                )

        self.backup = {}

    def state_dict(self):

        return {
            "decay": self.decay,
            "shadow": self.shadow
        }

    def load_state_dict(self, state):

        self.decay = state["decay"]

        self.shadow = {}

        for name, param in self.model.named_parameters():

            if name in state["shadow"]:

                self.shadow[name] = (
                    state["shadow"][name]
                    .clone()
                    .to(param.device)
                )


# =====================================================
# DEVICE
# =====================================================
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# =====================================================
# SEED
# =====================================================
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# =====================================================
# PATHS
# =====================================================
train_path = (
    "/home/mca/anushri_research_paper/"
    "project/recognition/gnhk_lmdb/train"
)

valid_path = (
    "/home/mca/anushri_research_paper/"
    "project/recognition/gnhk_lmdb/valid"
)


# =====================================================
# DATASETS
# =====================================================
train_dataset = LMDBDataset(train_path, transform=train_transform)
valid_dataset = LMDBDataset(valid_path, transform=valid_transform)

print(f"\nTrain Samples : {len(train_dataset)}")
print(f"Valid Samples : {len(valid_dataset)}")


# =====================================================
# DATALOADERS
# =====================================================
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    collate_fn=OCRCollateFn(),
    num_workers=12,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=64,
    shuffle=False,
    collate_fn=OCRCollateFn(),
    num_workers=12,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)


# =====================================================
# TOKENIZER
# =====================================================
tokenizer = Tokenizer()
decoder = CTCGreedyDecoder(tokenizer, beam_width=10)


# =====================================================
# MODEL
# =====================================================
model = OCRModel(num_classes=99).to(device)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTrainable Parameters: {total_params:,}")


# =====================================================
# FINE-TUNE: LOAD WEIGHTS ONLY (fresh optimizer/scheduler)
# Must happen before EMA is constructed, so EMA's shadow
# starts from these loaded weights, not random init.
# =====================================================
if args.finetune_from:

    print(f"\nFine-tuning from weights:\n{args.finetune_from}\n")

    state_dict = torch.load(args.finetune_from, map_location=device)

    model.load_state_dict(state_dict)

    print("Weights loaded. Starting FRESH optimizer/scheduler/early-stop.\n")


# =====================================================
# EMA
# =====================================================
ema = EMA(model, decay=0.999)


# =====================================================
# LOSS
# =====================================================
criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)


# =====================================================
# OPTIMIZER — DIFFERENTIAL LR
# =====================================================
backbone_param_ids = set(id(p) for p in model.backbone.parameters())

backbone_params = [p for p in model.parameters() if id(p) in backbone_param_ids]
head_params = [p for p in model.parameters() if id(p) not in backbone_param_ids]

optimizer = torch.optim.AdamW(
    [
        {"params": backbone_params, "lr": args.backbone_lr},
        {"params": head_params, "lr": args.head_lr}
    ],
    weight_decay=1e-4
)

print(
    f"\nOptimizer param groups: "
    f"backbone_lr={args.backbone_lr}, head_lr={args.head_lr} "
    f"({'DIFFERENTIAL' if args.backbone_lr != args.head_lr else 'SINGLE (equal)'})"
)


# =====================================================
# SETTINGS
# =====================================================
num_epochs = args.num_epochs
best_war = 0.0
early_stop_counter = 0
early_stop_patience = args.early_stop_patience
gradient_accumulation_steps = 2
start_epoch = 0


# =====================================================
# COSINE LR SCHEDULER
# =====================================================
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=num_epochs, eta_min=1e-6
)


# =====================================================
# AMP
# =====================================================
scaler = GradScaler()


# =====================================================
# EXPERIMENT NAME
# =====================================================
experiment_name = "convnext_hybrid_final"


# =====================================================
# RESOLVE EXPERIMENT DIRECTORY
# =====================================================
main_experiment_dir = os.path.join("experiments", experiment_name)
os.makedirs(main_experiment_dir, exist_ok=True)

resume_checkpoint_path = None

if args.resume:

    if args.resume_path is not None:
        resume_checkpoint_path = args.resume_path
        experiment_dir = os.path.dirname(resume_checkpoint_path)
    else:
        run_dirs = [
            os.path.join(main_experiment_dir, d)
            for d in os.listdir(main_experiment_dir)
            if d.startswith("run_")
            and os.path.isdir(os.path.join(main_experiment_dir, d))
        ]

        if len(run_dirs) == 0:
            raise FileNotFoundError(
                f"No run_* folders found under {main_experiment_dir} to resume from."
            )

        run_dirs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
        experiment_dir = run_dirs[0]
        resume_checkpoint_path = os.path.join(experiment_dir, "last_checkpoint.pth")

    if not os.path.exists(resume_checkpoint_path):
        raise FileNotFoundError(
            f"--resume was passed but no checkpoint found at:\n{resume_checkpoint_path}"
        )

else:

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = os.path.join(main_experiment_dir, f"run_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)


print(f"\nExperiment Name:\n{experiment_name}")
print(f"\nExperiment Directory:\n{experiment_dir}\n")


# =====================================================
# LOG FILE
# =====================================================
log_file = os.path.join(experiment_dir, "training_log.csv")

if not os.path.exists(log_file):
    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "valid_war", "lr"])


# =====================================================
# LOAD CHECKPOINT IF RESUMING
# =====================================================
if args.resume:

    print(f"\nResuming from checkpoint:\n{resume_checkpoint_path}\n")

    checkpoint = torch.load(resume_checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    ema.load_state_dict(checkpoint["ema_state_dict"])

    start_epoch = checkpoint["epoch"]
    best_war = checkpoint["best_war"]
    early_stop_counter = checkpoint["early_stop_counter"]

    print(
        f"Resuming at epoch {start_epoch + 1}/{num_epochs} | "
        f"best_war so far: {best_war:.2f}% | "
        f"early_stop_counter: {early_stop_counter}/{early_stop_patience}"
    )

elif args.finetune_from:

    print(
        f"Fine-tune phase starting fresh: epoch 1/{num_epochs}, "
        f"best_war reset to 0.0%, early_stop_counter reset to 0/{early_stop_patience}\n"
    )

else:

    print("\nStarting fresh run (no --resume or --finetune_from passed).\n")


# =====================================================
# TRAIN LOOP
# =====================================================
for epoch in range(start_epoch, num_epochs):

    print(f"\n{'='*60}")
    print(f"Epoch {epoch+1}/{num_epochs}")
    print(f"{'='*60}")

    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)

        targets, target_lengths = tokenizer.batch_encode(labels)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        with autocast():

            logits = model(images)
            logits = logits.permute(1, 0, 2)
            log_probs = logits.log_softmax(2)

            batch_size = images.size(0)
            input_lengths = torch.full(
                size=(batch_size,), fill_value=logits.size(0), dtype=torch.long
            ).to(device)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            if not args.disable_entropy_reg:
                frame_probs = log_probs.exp()
                blank_prob = frame_probs[:, :, 0]
                blank_confidence_penalty = blank_prob.mean()
                loss = loss + args.entropy_reg_weight * blank_confidence_penalty

            loss = loss / gradient_accumulation_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % gradient_accumulation_steps == 0:

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            ema.update()

        running_loss += loss.item()

        if batch_idx % 50 == 0:
            avg_loss = running_loss / (batch_idx + 1)
            backbone_lr_now = optimizer.param_groups[0]['lr']
            head_lr_now = optimizer.param_groups[1]['lr']

            print(
                f"Epoch [{epoch+1}/{num_epochs}] "
                f"Batch [{batch_idx}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f} "
                f"Avg: {avg_loss:.4f} "
                f"LR(backbone): {backbone_lr_now:.8f} "
                f"LR(head): {head_lr_now:.8f}"
            )

    epoch_loss = running_loss / len(train_loader)
    scheduler.step()
    current_lr = optimizer.param_groups[1]['lr']

    print(f"\nTrain Loss: {epoch_loss:.4f}")

    ema.apply_shadow()

    model.eval()
    total_words = 0
    correct_words = 0
    sample_print_count = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device)
            logits = model(images)
            preds, confidences = decoder.decode(logits)

            for idx in range(len(labels)):

                gt = labels[idx].strip().lower()
                pred = preds[idx].strip().lower()
                total_words += 1

                if gt == pred:
                    correct_words += 1

                if sample_print_count < 10:
                    print("\nGT   :", gt)
                    print("PRED :", pred)
                    print("-" * 40)
                    sample_print_count += 1

    valid_war = 100 * correct_words / total_words if total_words > 0 else 0.0

    print(f"\nValidation WAR: {valid_war:.2f}%")

    ema.restore()

    with open(log_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch + 1, epoch_loss, valid_war, current_lr])

    if valid_war > best_war:

        best_war = valid_war
        early_stop_counter = 0

        ema.apply_shadow()
        torch.save(model.state_dict(), os.path.join(experiment_dir, "best_model.pth"))
        ema.restore()

        print(f"\nBest model updated (WAR: {best_war:.2f}%)")

    else:

        early_stop_counter += 1
        print(f"\nNo improvement: {early_stop_counter}/{early_stop_patience}")

    if (epoch + 1) % 10 == 0:
        checkpoint_path = os.path.join(experiment_dir, f"checkpoint_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"\nSaved:\n{checkpoint_path}")

    resume_state = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "best_war": best_war,
        "early_stop_counter": early_stop_counter
    }

    last_checkpoint_path = os.path.join(experiment_dir, "last_checkpoint.pth")
    tmp_path = last_checkpoint_path + ".tmp"
    torch.save(resume_state, tmp_path)
    os.replace(tmp_path, last_checkpoint_path)

    if early_stop_counter >= early_stop_patience:
        print("\nEarly stopping triggered.")
        break


# =====================================================
# SAVE FINAL MODEL
# =====================================================
ema.apply_shadow()
torch.save(model.state_dict(), os.path.join(experiment_dir, "final_model.pth"))
ema.restore()

print(f"\nFinal model saved to:\n{experiment_dir}")
print("\nTraining completed.")
# 82 car # =====================================================
# # IMPORTS
# # =====================================================
# import os
# import csv
# import random
# import argparse
# import numpy as np

# from datetime import datetime

# import torch
# import torch.nn as nn

# from torch.cuda.amp import (
#     autocast,
#     GradScaler
# )

# from torch.utils.data import DataLoader

# from dataset.lmdb_dataset import LMDBDataset

# from dataset.transforms import (
#     train_transform,
#     valid_transform
# )

# from dataset.collate_fn import OCRCollateFn

# from models.ocr_model import OCRModel

# from utils.tokenizer import Tokenizer
# from utils.ctc_decode import CTCGreedyDecoder


# # =====================================================
# # CLI ARGS
# # =====================================================
# parser = argparse.ArgumentParser()

# parser.add_argument(
#     "--resume",
#     action="store_true",
#     help="Resume from the last checkpoint instead of starting fresh."
# )

# parser.add_argument(
#     "--resume_path",
#     type=str,
#     default=None,
#     help=(
#         "Explicit path to a last_checkpoint.pth to resume from. "
#         "If --resume is passed without this, the script auto-finds "
#         "the most recently modified run_* folder under "
#         "experiments/convnext_hybrid_final/ and uses its "
#         "last_checkpoint.pth."
#     )
# )

# # =====================================================
# # TIER 2 FLAGS — each independently toggleable so you can
# # disable just one without touching code, then resume.
# # =====================================================
# parser.add_argument(
#     "--backbone_lr",
#     type=float,
#     default=1e-5,
#     help="LR for backbone params (differential LR). Set equal to --head_lr to disable differential LR."
# )

# parser.add_argument(
#     "--head_lr",
#     type=float,
#     default=5e-5,
#     help="LR for all non-backbone params."
# )

# parser.add_argument(
#     "--disable_entropy_reg",
#     action="store_true",
#     help="Turn off CTC blank-confidence regularization (on by default)."
# )

# parser.add_argument(
#     "--entropy_reg_weight",
#     type=float,
#     default=0.02,
#     help="Weight for the blank-confidence penalty term. Roadmap suggested range: 0.01-0.05."
# )

# args = parser.parse_args()


# # =====================================================
# # TF32
# # =====================================================
# torch.backends.cuda.matmul.allow_tf32 = True

# torch.backends.cudnn.allow_tf32 = True


# # =====================================================
# # EMA
# # =====================================================
# class EMA:

#     def __init__(
#         self,
#         model,
#         decay=0.999
#     ):

#         self.model = model

#         self.decay = decay

#         self.shadow = {}

#         self.backup = {}

#         for name, param in model.named_parameters():

#             if param.requires_grad:

#                 self.shadow[name] = (
#                     param.data.clone()
#                 )

#     # =================================================
#     # UPDATE
#     # =================================================
#     def update(self):

#         for name, param in self.model.named_parameters():

#             if param.requires_grad:

#                 if name not in self.shadow:

#                     self.shadow[name] = (
#                         param.data.clone()
#                     )

#                 new_average = (
#                     (1.0 - self.decay)
#                     * param.data
#                     +
#                     self.decay
#                     * self.shadow[name]
#                 )

#                 self.shadow[name] = (
#                     new_average.clone()
#                 )

#     # =================================================
#     # APPLY SHADOW
#     # =================================================
#     def apply_shadow(self):

#         for name, param in self.model.named_parameters():

#             if param.requires_grad:

#                 self.backup[name] = (
#                     param.data.clone()
#                 )

#                 param.data = (
#                     self.shadow[name]
#                 )

#     # =================================================
#     # RESTORE
#     # =================================================
#     def restore(self):

#         for name, param in self.model.named_parameters():

#             if param.requires_grad:

#                 param.data = (
#                     self.backup[name]
#                 )

#         self.backup = {}

#     # =================================================
#     # STATE DICT (for checkpointing)
#     # =================================================
#     def state_dict(self):

#         return {
#             "decay": self.decay,
#             "shadow": self.shadow
#         }

#     # =================================================
#     # LOAD STATE DICT (for resuming)
#     # =================================================
#     def load_state_dict(self, state):

#         self.decay = state["decay"]

#         # Move shadow tensors to the same device as the
#         # live model params, in case checkpoint was saved
#         # from a different device.
#         self.shadow = {}

#         for name, param in self.model.named_parameters():

#             if name in state["shadow"]:

#                 self.shadow[name] = (
#                     state["shadow"][name]
#                     .clone()
#                     .to(param.device)
#                 )


# # =====================================================
# # DEVICE
# # =====================================================
# device = torch.device(
#     "cuda"
#     if torch.cuda.is_available()
#     else "cpu"
# )

# print("Using device:", device)


# # =====================================================
# # SEED
# # =====================================================
# SEED = 42

# random.seed(SEED)

# np.random.seed(SEED)

# torch.manual_seed(SEED)

# torch.cuda.manual_seed_all(SEED)

# torch.backends.cudnn.deterministic = True

# torch.backends.cudnn.benchmark = False


# # =====================================================
# # PATHS
# # =====================================================
# train_path = (
#     "/home/mca/anushri_research_paper/"
#     "project/recognition/gnhk_lmdb/train"
# )

# valid_path = (
#     "/home/mca/anushri_research_paper/"
#     "project/recognition/gnhk_lmdb/valid"
# )


# # =====================================================
# # DATASETS
# # =====================================================
# train_dataset = LMDBDataset(
#     train_path,
#     transform=train_transform
# )

# valid_dataset = LMDBDataset(
#     valid_path,
#     transform=valid_transform
# )

# print(
#     f"\nTrain Samples : {len(train_dataset)}"
# )

# print(
#     f"Valid Samples : {len(valid_dataset)}"
# )


# # =====================================================
# # DATALOADERS
# # =====================================================
# train_loader = DataLoader(
#     train_dataset,
#     batch_size=16,
#     shuffle=True,
#     collate_fn=OCRCollateFn(),
#     num_workers=8,
#     pin_memory=True,
#     persistent_workers=True
# )

# valid_loader = DataLoader(
#     valid_dataset,
#     batch_size=16,
#     shuffle=False,
#     collate_fn=OCRCollateFn(),
#     num_workers=8,
#     pin_memory=True,
#     persistent_workers=True
# )


# # =====================================================
# # TOKENIZER
# # =====================================================
# tokenizer = Tokenizer()

# decoder = CTCGreedyDecoder(
#     tokenizer,
#     beam_width=10
# )


# # =====================================================
# # MODEL
# # =====================================================
# model = OCRModel(
#     num_classes=99
# ).to(device)

# total_params = sum(
#     p.numel()
#     for p in model.parameters()
#     if p.requires_grad
# )

# print(
#     f"\nTrainable Parameters: "
#     f"{total_params:,}"
# )


# # =====================================================
# # EMA
# # =====================================================
# ema = EMA(
#     model,
#     decay=0.999
# )


# # =====================================================
# # LOSS
# # =====================================================
# criterion = nn.CTCLoss(
#     blank=0,
#     reduction='mean',
#     zero_infinity=True
# )


# # =====================================================
# # OPTIMIZER — DIFFERENTIAL LR
# # Backbone gets a gentler LR since it changed stage
# # (stage4 -> stage3). Everything else keeps the original LR.
# # Set --backbone_lr == --head_lr to fall back to a single LR.
# # =====================================================
# backbone_param_ids = set(
#     id(p) for p in model.backbone.parameters()
# )

# backbone_params = [
#     p for p in model.parameters()
#     if id(p) in backbone_param_ids
# ]

# head_params = [
#     p for p in model.parameters()
#     if id(p) not in backbone_param_ids
# ]

# optimizer = torch.optim.AdamW(

#     [
#         {"params": backbone_params, "lr": args.backbone_lr},
#         {"params": head_params, "lr": args.head_lr}
#     ],

#     weight_decay=1e-4
# )

# print(
#     f"\nOptimizer param groups: "
#     f"backbone_lr={args.backbone_lr}, head_lr={args.head_lr} "
#     f"({'DIFFERENTIAL' if args.backbone_lr != args.head_lr else 'SINGLE (equal)'})"
# )


# # =====================================================
# # SETTINGS
# # =====================================================
# num_epochs = 300

# best_war = 0.0

# early_stop_counter = 0

# early_stop_patience = 25

# gradient_accumulation_steps = 2

# start_epoch = 0  # 0-indexed; loop uses range(start_epoch, num_epochs)


# # =====================================================
# # COSINE LR SCHEDULER
# # =====================================================
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

#     optimizer,

#     T_max=num_epochs,

#     eta_min=1e-6
# )


# # =====================================================
# # AMP
# # =====================================================
# scaler = GradScaler()


# # =====================================================
# # EXPERIMENT NAME
# # =====================================================
# experiment_name = (
#     "convnext_hybrid_final"
# )


# # =====================================================
# # RESOLVE EXPERIMENT DIRECTORY
# # (new run, OR reuse existing run if resuming)
# # =====================================================
# main_experiment_dir = os.path.join(
#     "experiments",
#     experiment_name
# )

# os.makedirs(
#     main_experiment_dir,
#     exist_ok=True
# )

# resume_checkpoint_path = None

# if args.resume:

#     if args.resume_path is not None:

#         resume_checkpoint_path = args.resume_path

#         experiment_dir = os.path.dirname(
#             resume_checkpoint_path
#         )

#     else:

#         # Auto-find the most recently modified run_* folder
#         run_dirs = [
#             os.path.join(main_experiment_dir, d)
#             for d in os.listdir(main_experiment_dir)
#             if d.startswith("run_")
#             and os.path.isdir(os.path.join(main_experiment_dir, d))
#         ]

#         if len(run_dirs) == 0:

#             raise FileNotFoundError(
#                 "No run_* folders found under "
#                 f"{main_experiment_dir} to resume from."
#             )

#         run_dirs.sort(
#             key=lambda d: os.path.getmtime(d),
#             reverse=True
#         )

#         experiment_dir = run_dirs[0]

#         resume_checkpoint_path = os.path.join(
#             experiment_dir,
#             "last_checkpoint.pth"
#         )

#     if not os.path.exists(resume_checkpoint_path):

#         raise FileNotFoundError(
#             f"--resume was passed but no checkpoint found at:\n"
#             f"{resume_checkpoint_path}"
#         )

# else:

#     # Fresh run — new timestamped folder, as before
#     timestamp = datetime.now().strftime(
#         "%Y%m%d_%H%M%S"
#     )

#     experiment_dir = os.path.join(
#         main_experiment_dir,
#         f"run_{timestamp}"
#     )

#     os.makedirs(
#         experiment_dir,
#         exist_ok=True
#     )


# # =====================================================
# # INFO
# # =====================================================
# print(
#     f"\nExperiment Name:\n"
#     f"{experiment_name}"
# )

# print(
#     f"\nExperiment Directory:\n"
#     f"{experiment_dir}\n"
# )


# # =====================================================
# # LOG FILE (create if new, keep+append if resuming)
# # =====================================================
# log_file = os.path.join(
#     experiment_dir,
#     "training_log.csv"
# )

# if not os.path.exists(log_file):

#     with open(log_file, "w", newline="") as f:

#         writer = csv.writer(f)

#         writer.writerow([
#             "epoch",
#             "train_loss",
#             "valid_war",
#             "lr"
#         ])


# # =====================================================
# # LOAD CHECKPOINT IF RESUMING
# # =====================================================
# if args.resume:

#     print(
#         f"\nResuming from checkpoint:\n"
#         f"{resume_checkpoint_path}\n"
#     )

#     checkpoint = torch.load(
#         resume_checkpoint_path,
#         map_location=device
#     )

#     model.load_state_dict(
#         checkpoint["model_state_dict"]
#     )

#     optimizer.load_state_dict(
#         checkpoint["optimizer_state_dict"]
#     )

#     scheduler.load_state_dict(
#         checkpoint["scheduler_state_dict"]
#     )

#     scaler.load_state_dict(
#         checkpoint["scaler_state_dict"]
#     )

#     ema.load_state_dict(
#         checkpoint["ema_state_dict"]
#     )

#     start_epoch = checkpoint["epoch"]  # next epoch to run (0-indexed)

#     best_war = checkpoint["best_war"]

#     early_stop_counter = checkpoint["early_stop_counter"]

#     print(
#         f"Resuming at epoch {start_epoch + 1}/{num_epochs} | "
#         f"best_war so far: {best_war:.2f}% | "
#         f"early_stop_counter: {early_stop_counter}/{early_stop_patience}"
#     )

# else:

#     print(
#         "\nStarting fresh run (no --resume passed).\n"
#     )


# # =====================================================
# # TRAIN LOOP
# # =====================================================
# for epoch in range(start_epoch, num_epochs):

#     print(
#         f"\n{'='*60}"
#     )

#     print(
#         f"Epoch {epoch+1}/{num_epochs}"
#     )

#     print(
#         f"{'='*60}"
#     )

#     # =================================================
#     # TRAIN
#     # =================================================
#     model.train()

#     running_loss = 0.0

#     optimizer.zero_grad()

#     for batch_idx, (images, labels) in enumerate(train_loader):

#         images = images.to(device)

#         # ------------------------------------------------
#         # ENCODE LABELS
#         # ------------------------------------------------
#         targets, target_lengths = tokenizer.batch_encode(
#             labels
#         )

#         targets = targets.to(device)

#         target_lengths = target_lengths.to(device)

#         # ------------------------------------------------
#         # AMP
#         # ------------------------------------------------
#         with autocast():

#             logits = model(images)

#             logits = logits.permute(1, 0, 2)

#             log_probs = logits.log_softmax(2)

#             batch_size = images.size(0)

#             input_lengths = torch.full(
#                 size=(batch_size,),
#                 fill_value=logits.size(0),
#                 dtype=torch.long
#             ).to(device)

#             loss = criterion(
#                 log_probs,
#                 targets,
#                 input_lengths,
#                 target_lengths
#             )

#             # ------------------------------------------------
#             # CTC BLANK-CONFIDENCE REGULARIZATION
#             # Penalizes the average probability mass assigned
#             # to the blank token across all timesteps/batch.
#             # Targets over-confident blank predictions that
#             # cause characters to get dropped (length_mismatch
#             # error bucket), without touching architecture or
#             # data pipeline.
#             # ------------------------------------------------
#             if not args.disable_entropy_reg:

#                 frame_probs = log_probs.exp()  # (T, B, C)

#                 blank_prob = frame_probs[:, :, 0]  # blank = class 0

#                 blank_confidence_penalty = blank_prob.mean()

#                 loss = (
#                     loss
#                     +
#                     args.entropy_reg_weight
#                     * blank_confidence_penalty
#                 )

#             loss = (
#                 loss /
#                 gradient_accumulation_steps
#             )

#         # ------------------------------------------------
#         # BACKPROP
#         # ------------------------------------------------
#         scaler.scale(loss).backward()

#         # ------------------------------------------------
#         # OPTIMIZER STEP
#         # ------------------------------------------------
#         if (
#             (batch_idx + 1)
#             %
#             gradient_accumulation_steps
#             ==
#             0
#         ):

#             torch.nn.utils.clip_grad_norm_(
#                 model.parameters(),
#                 max_norm=5
#             )

#             scaler.step(optimizer)

#             scaler.update()

#             optimizer.zero_grad()

#             # --------------------------------------------
#             # EMA UPDATE
#             # --------------------------------------------
#             ema.update()

#         running_loss += loss.item()

#         # ------------------------------------------------
#         # LOGGING
#         # ------------------------------------------------
#         if batch_idx % 50 == 0:

#             avg_loss = (
#                 running_loss / (batch_idx + 1)
#             )

#             backbone_lr_now = (
#                 optimizer.param_groups[0]['lr']
#             )

#             head_lr_now = (
#                 optimizer.param_groups[1]['lr']
#             )

#             print(
#                 f"Epoch [{epoch+1}/{num_epochs}] "
#                 f"Batch [{batch_idx}/{len(train_loader)}] "
#                 f"Loss: {loss.item():.4f} "
#                 f"Avg: {avg_loss:.4f} "
#                 f"LR(backbone): {backbone_lr_now:.8f} "
#                 f"LR(head): {head_lr_now:.8f}"
#             )

#     # =================================================
#     # EPOCH LOSS
#     # =================================================
#     epoch_loss = (
#         running_loss / len(train_loader)
#     )

#     scheduler.step()

#     current_lr = (
#         optimizer.param_groups[1]['lr']
#     )  # head LR logged to CSV as the reference LR

#     print(
#         f"\nTrain Loss: "
#         f"{epoch_loss:.4f}"
#     )

#     # =================================================
#     # APPLY EMA
#     # =================================================
#     ema.apply_shadow()

#     # =================================================
#     # VALIDATION
#     # =================================================
#     model.eval()

#     total_words = 0

#     correct_words = 0

#     sample_print_count = 0

#     with torch.no_grad():

#         for images, labels in valid_loader:

#             images = images.to(device)

#             logits = model(images)

#             preds, confidences = decoder.decode(
#                 logits
#             )

#             for idx in range(len(labels)):

#                 gt = labels[idx].strip().lower()

#                 pred = preds[idx].strip().lower()

#                 total_words += 1

#                 if gt == pred:

#                     correct_words += 1

#                 # ----------------------------------------
#                 # SAMPLE PRINTS
#                 # ----------------------------------------
#                 if sample_print_count < 10:

#                     print("\nGT   :", gt)

#                     print("PRED :", pred)

#                     print("-" * 40)

#                     sample_print_count += 1

#     # =================================================
#     # VALID WAR
#     # =================================================
#     if total_words > 0:

#         valid_war = (
#             100 * correct_words / total_words
#         )

#     else:

#         valid_war = 0.0

#     print(
#         f"\nValidation WAR: "
#         f"{valid_war:.2f}%"
#     )

#     # =================================================
#     # RESTORE EMA
#     # =================================================
#     ema.restore()

#     # =================================================
#     # SAVE LOG
#     # =================================================
#     with open(log_file, "a", newline="") as f:

#         writer = csv.writer(f)

#         writer.writerow([
#             epoch + 1,
#             epoch_loss,
#             valid_war,
#             current_lr
#         ])

#     # =================================================
#     # SAVE BEST MODEL
#     # =================================================
#     if valid_war > best_war:

#         best_war = valid_war

#         early_stop_counter = 0

#         # --------------------------------------------
#         # SAVE EMA WEIGHTS
#         # --------------------------------------------
#         ema.apply_shadow()

#         torch.save(
#             model.state_dict(),
#             os.path.join(
#                 experiment_dir,
#                 "best_model.pth"
#             )
#         )

#         ema.restore()

#         print(
#             f"\nBest model updated "
#             f"(WAR: {best_war:.2f}%)"
#         )

#     else:

#         early_stop_counter += 1

#         print(
#             f"\nNo improvement: "
#             f"{early_stop_counter}/"
#             f"{early_stop_patience}"
#         )

#     # =================================================
#     # SAVE PERIODIC NAMED CHECKPOINT (unchanged, every 10)
#     # =================================================
#     if (epoch + 1) % 10 == 0:

#         checkpoint_path = os.path.join(
#             experiment_dir,
#             f"checkpoint_epoch_{epoch+1}.pth"
#         )

#         torch.save(
#             model.state_dict(),
#             checkpoint_path
#         )

#         print(
#             f"\nSaved:\n"
#             f"{checkpoint_path}"
#         )

#     # =================================================
#     # SAVE FULL RESUME CHECKPOINT (every epoch, overwritten)
#     # This is what --resume reads from.
#     # =================================================
#     resume_state = {
#         "epoch": epoch + 1,  # next epoch to run if resumed
#         "model_state_dict": model.state_dict(),
#         "optimizer_state_dict": optimizer.state_dict(),
#         "scheduler_state_dict": scheduler.state_dict(),
#         "scaler_state_dict": scaler.state_dict(),
#         "ema_state_dict": ema.state_dict(),
#         "best_war": best_war,
#         "early_stop_counter": early_stop_counter
#     }

#     last_checkpoint_path = os.path.join(
#         experiment_dir,
#         "last_checkpoint.pth"
#     )

#     # Write to a temp file first, then replace — avoids a
#     # corrupted checkpoint if the process is killed mid-write.
#     tmp_path = last_checkpoint_path + ".tmp"

#     torch.save(resume_state, tmp_path)

#     os.replace(tmp_path, last_checkpoint_path)

#     # =================================================
#     # EARLY STOPPING
#     # =================================================
#     if early_stop_counter >= early_stop_patience:

#         print(
#             "\nEarly stopping triggered."
#         )

#         break


# # =====================================================
# # SAVE FINAL MODEL
# # =====================================================
# ema.apply_shadow()

# torch.save(
#     model.state_dict(),
#     os.path.join(
#         experiment_dir,
#         "final_model.pth"
#     )
# )

# ema.restore()

# print(
#     f"\nFinal model saved to:\n"
#     f"{experiment_dir}"
# )

# print("\nTraining completed.")
# # # =====================================================
# # # IMPORTS
# # # =====================================================
# # import os
# # import csv
# # import random
# # import numpy as np

# # from datetime import datetime

# # import torch
# # import torch.nn as nn

# # from torch.cuda.amp import (
# #     autocast,
# #     GradScaler
# # )

# # from torch.utils.data import DataLoader

# # from dataset.lmdb_dataset import LMDBDataset

# # from dataset.transforms import (
# #     train_transform,
# #     valid_transform
# # )

# # from dataset.collate_fn import OCRCollateFn

# # from models.ocr_model import OCRModel

# # from utils.tokenizer import Tokenizer
# # from utils.ctc_decode import CTCGreedyDecoder


# # # =====================================================
# # # TF32
# # # =====================================================
# # torch.backends.cuda.matmul.allow_tf32 = True

# # torch.backends.cudnn.allow_tf32 = True


# # # =====================================================
# # # EMA
# # # =====================================================
# # class EMA:

# #     def __init__(
# #         self,
# #         model,
# #         decay=0.999
# #     ):

# #         self.model = model

# #         self.decay = decay

# #         self.shadow = {}

# #         self.backup = {}

# #         for name, param in model.named_parameters():

# #             if param.requires_grad:

# #                 self.shadow[name] = (
# #                     param.data.clone()
# #                 )

# #     # =================================================
# #     # UPDATE
# #     # =================================================
# #     def update(self):

# #         for name, param in self.model.named_parameters():

# #             if param.requires_grad:

# #                 if name not in self.shadow:

# #                     self.shadow[name] = (
# #                         param.data.clone()
# #                     )

# #                 new_average = (
# #                     (1.0 - self.decay)
# #                     * param.data
# #                     +
# #                     self.decay
# #                     * self.shadow[name]
# #                 )

# #                 self.shadow[name] = (
# #                     new_average.clone()
# #                 )

# #     # =================================================
# #     # APPLY SHADOW
# #     # =================================================
# #     def apply_shadow(self):

# #         for name, param in self.model.named_parameters():

# #             if param.requires_grad:

# #                 self.backup[name] = (
# #                     param.data.clone()
# #                 )

# #                 param.data = (
# #                     self.shadow[name]
# #                 )

# #     # =================================================
# #     # RESTORE
# #     # =================================================
# #     def restore(self):

# #         for name, param in self.model.named_parameters():

# #             if param.requires_grad:

# #                 param.data = (
# #                     self.backup[name]
# #                 )

# #         self.backup = {}


# # # =====================================================
# # # DEVICE
# # # =====================================================
# # device = torch.device(
# #     "cuda"
# #     if torch.cuda.is_available()
# #     else "cpu"
# # )

# # print("Using device:", device)


# # # =====================================================
# # # SEED
# # # =====================================================
# # SEED = 42

# # random.seed(SEED)

# # np.random.seed(SEED)

# # torch.manual_seed(SEED)

# # torch.cuda.manual_seed_all(SEED)

# # torch.backends.cudnn.deterministic = True

# # torch.backends.cudnn.benchmark = False


# # # =====================================================
# # # PATHS
# # # =====================================================
# # train_path = (
# #     "/home/mca/anushri_research_paper/"
# #     "project/recognition/gnhk_lmdb/train"
# # )

# # valid_path = (
# #     "/home/mca/anushri_research_paper/"
# #     "project/recognition/gnhk_lmdb/valid"
# # )


# # # =====================================================
# # # DATASETS
# # # =====================================================
# # train_dataset = LMDBDataset(
# #     train_path,
# #     transform=train_transform
# # )

# # valid_dataset = LMDBDataset(
# #     valid_path,
# #     transform=valid_transform
# # )

# # print(
# #     f"\nTrain Samples : {len(train_dataset)}"
# # )

# # print(
# #     f"Valid Samples : {len(valid_dataset)}"
# # )


# # # =====================================================
# # # DATALOADERS
# # # =====================================================
# # train_loader = DataLoader(
# #     train_dataset,
# #     batch_size=16,
# #     shuffle=True,
# #     collate_fn=OCRCollateFn(),
# #     num_workers=8,
# #     pin_memory=True,
# #     persistent_workers=True
# # )

# # valid_loader = DataLoader(
# #     valid_dataset,
# #     batch_size=16,
# #     shuffle=False,
# #     collate_fn=OCRCollateFn(),
# #     num_workers=8,
# #     pin_memory=True,
# #     persistent_workers=True
# # )


# # # =====================================================
# # # TOKENIZER
# # # =====================================================
# # tokenizer = Tokenizer()

# # decoder = CTCGreedyDecoder(
# #     tokenizer,
# #     beam_width=10
# # )


# # # =====================================================
# # # MODEL
# # # =====================================================
# # model = OCRModel(
# #     num_classes=99
# # ).to(device)

# # total_params = sum(
# #     p.numel()
# #     for p in model.parameters()
# #     if p.requires_grad
# # )

# # print(
# #     f"\nTrainable Parameters: "
# #     f"{total_params:,}"
# # )


# # # =====================================================
# # # EMA
# # # =====================================================
# # ema = EMA(
# #     model,
# #     decay=0.999
# # )


# # # =====================================================
# # # LOSS
# # # =====================================================
# # criterion = nn.CTCLoss(
# #     blank=0,
# #     reduction='mean',
# #     zero_infinity=True
# # )


# # # =====================================================
# # # OPTIMIZER
# # # =====================================================
# # optimizer = torch.optim.AdamW(

# #     model.parameters(),

# #     lr=5e-5,

# #     weight_decay=1e-4
# # )


# # # =====================================================
# # # SETTINGS
# # # =====================================================
# # num_epochs = 300

# # best_war = 0.0

# # early_stop_counter = 0

# # early_stop_patience = 25

# # gradient_accumulation_steps = 2


# # # =====================================================
# # # COSINE LR SCHEDULER
# # # =====================================================
# # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

# #     optimizer,

# #     T_max=num_epochs,

# #     eta_min=1e-6
# # )


# # # =====================================================
# # # AMP
# # # =====================================================
# # scaler = GradScaler()


# # # =====================================================
# # # EXPERIMENT NAME
# # # =====================================================
# # experiment_name = (
# #     "convnext_hybrid_final"
# # )


# # # =====================================================
# # # TIMESTAMP
# # # =====================================================
# # timestamp = datetime.now().strftime(
# #     "%Y%m%d_%H%M%S"
# # )


# # # =====================================================
# # # EXPERIMENT DIRECTORY
# # # =====================================================
# # main_experiment_dir = os.path.join(
# #     "experiments",
# #     experiment_name
# # )

# # os.makedirs(
# #     main_experiment_dir,
# #     exist_ok=True
# # )

# # experiment_dir = os.path.join(
# #     main_experiment_dir,
# #     f"run_{timestamp}"
# # )

# # os.makedirs(
# #     experiment_dir,
# #     exist_ok=True
# # )


# # # =====================================================
# # # INFO
# # # =====================================================
# # print(
# #     f"\nExperiment Name:\n"
# #     f"{experiment_name}"
# # )

# # print(
# #     f"\nExperiment Directory:\n"
# #     f"{experiment_dir}\n"
# # )


# # # =====================================================
# # # LOG FILE
# # # =====================================================
# # log_file = os.path.join(
# #     experiment_dir,
# #     "training_log.csv"
# # )

# # with open(log_file, "w", newline="") as f:

# #     writer = csv.writer(f)

# #     writer.writerow([
# #         "epoch",
# #         "train_loss",
# #         "valid_war",
# #         "lr"
# #     ])


# # # =====================================================
# # # TRAIN LOOP
# # # =====================================================
# # for epoch in range(num_epochs):

# #     print(
# #         f"\n{'='*60}"
# #     )

# #     print(
# #         f"Epoch {epoch+1}/{num_epochs}"
# #     )

# #     print(
# #         f"{'='*60}"
# #     )

# #     # =================================================
# #     # TRAIN
# #     # =================================================
# #     model.train()

# #     running_loss = 0.0

# #     optimizer.zero_grad()

# #     for batch_idx, (images, labels) in enumerate(train_loader):

# #         images = images.to(device)

# #         # ------------------------------------------------
# #         # ENCODE LABELS
# #         # ------------------------------------------------
# #         targets, target_lengths = tokenizer.batch_encode(
# #             labels
# #         )

# #         targets = targets.to(device)

# #         target_lengths = target_lengths.to(device)

# #         # ------------------------------------------------
# #         # AMP
# #         # ------------------------------------------------
# #         with autocast():

# #             logits = model(images)

# #             logits = logits.permute(1, 0, 2)

# #             log_probs = logits.log_softmax(2)

# #             batch_size = images.size(0)

# #             input_lengths = torch.full(
# #                 size=(batch_size,),
# #                 fill_value=logits.size(0),
# #                 dtype=torch.long
# #             ).to(device)

# #             loss = criterion(
# #                 log_probs,
# #                 targets,
# #                 input_lengths,
# #                 target_lengths
# #             )

# #             loss = (
# #                 loss /
# #                 gradient_accumulation_steps
# #             )

# #         # ------------------------------------------------
# #         # BACKPROP
# #         # ------------------------------------------------
# #         scaler.scale(loss).backward()

# #         # ------------------------------------------------
# #         # OPTIMIZER STEP
# #         # ------------------------------------------------
# #         if (
# #             (batch_idx + 1)
# #             %
# #             gradient_accumulation_steps
# #             ==
# #             0
# #         ):

# #             torch.nn.utils.clip_grad_norm_(
# #                 model.parameters(),
# #                 max_norm=5
# #             )

# #             scaler.step(optimizer)

# #             scaler.update()

# #             optimizer.zero_grad()

# #             # --------------------------------------------
# #             # EMA UPDATE
# #             # --------------------------------------------
# #             ema.update()

# #         running_loss += loss.item()

# #         # ------------------------------------------------
# #         # LOGGING
# #         # ------------------------------------------------
# #         if batch_idx % 50 == 0:

# #             avg_loss = (
# #                 running_loss / (batch_idx + 1)
# #             )

# #             current_lr = (
# #                 optimizer.param_groups[0]['lr']
# #             )

# #             print(
# #                 f"Epoch [{epoch+1}/{num_epochs}] "
# #                 f"Batch [{batch_idx}/{len(train_loader)}] "
# #                 f"Loss: {loss.item():.4f} "
# #                 f"Avg: {avg_loss:.4f} "
# #                 f"LR: {current_lr:.8f}"
# #             )

# #     # =================================================
# #     # EPOCH LOSS
# #     # =================================================
# #     epoch_loss = (
# #         running_loss / len(train_loader)
# #     )

# #     scheduler.step()

# #     current_lr = (
# #         optimizer.param_groups[0]['lr']
# #     )

# #     print(
# #         f"\nTrain Loss: "
# #         f"{epoch_loss:.4f}"
# #     )

# #     # =================================================
# #     # APPLY EMA
# #     # =================================================
# #     ema.apply_shadow()

# #     # =================================================
# #     # VALIDATION
# #     # =================================================
# #     model.eval()

# #     total_words = 0

# #     correct_words = 0

# #     sample_print_count = 0

# #     with torch.no_grad():

# #         for images, labels in valid_loader:

# #             images = images.to(device)

# #             logits = model(images)

# #             preds, confidences = decoder.decode(
# #                 logits
# #             )

# #             for idx in range(len(labels)):

# #                 gt = labels[idx].strip().lower()

# #                 pred = preds[idx].strip().lower()

# #                 total_words += 1

# #                 if gt == pred:

# #                     correct_words += 1

# #                 # ----------------------------------------
# #                 # SAMPLE PRINTS
# #                 # ----------------------------------------
# #                 if sample_print_count < 10:

# #                     print("\nGT   :", gt)

# #                     print("PRED :", pred)

# #                     print("-" * 40)

# #                     sample_print_count += 1

# #     # =================================================
# #     # VALID WAR
# #     # =================================================
# #     if total_words > 0:

# #         valid_war = (
# #             100 * correct_words / total_words
# #         )

# #     else:

# #         valid_war = 0.0

# #     print(
# #         f"\nValidation WAR: "
# #         f"{valid_war:.2f}%"
# #     )

# #     # =================================================
# #     # RESTORE EMA
# #     # =================================================
# #     ema.restore()

# #     # =================================================
# #     # SAVE LOG
# #     # =================================================
# #     with open(log_file, "a", newline="") as f:

# #         writer = csv.writer(f)

# #         writer.writerow([
# #             epoch + 1,
# #             epoch_loss,
# #             valid_war,
# #             current_lr
# #         ])

# #     # =================================================
# #     # SAVE BEST MODEL
# #     # =================================================
# #     if valid_war > best_war:

# #         best_war = valid_war

# #         early_stop_counter = 0

# #         # --------------------------------------------
# #         # SAVE EMA WEIGHTS
# #         # --------------------------------------------
# #         ema.apply_shadow()

# #         torch.save(
# #             model.state_dict(),
# #             os.path.join(
# #                 experiment_dir,
# #                 "best_model.pth"
# #             )
# #         )

# #         ema.restore()

# #         print(
# #             f"\nBest model updated "
# #             f"(WAR: {best_war:.2f}%)"
# #         )

# #     else:

# #         early_stop_counter += 1

# #         print(
# #             f"\nNo improvement: "
# #             f"{early_stop_counter}/"
# #             f"{early_stop_patience}"
# #         )

# #     # =================================================
# #     # SAVE CHECKPOINTS
# #     # =================================================
# #     if (epoch + 1) % 10 == 0:

# #         checkpoint_path = os.path.join(
# #             experiment_dir,
# #             f"checkpoint_epoch_{epoch+1}.pth"
# #         )

# #         torch.save(
# #             model.state_dict(),
# #             checkpoint_path
# #         )

# #         print(
# #             f"\nSaved:\n"
# #             f"{checkpoint_path}"
# #         )

# #     # =================================================
# #     # EARLY STOPPING
# #     # =================================================
# #     if early_stop_counter >= early_stop_patience:

# #         print(
# #             "\nEarly stopping triggered."
# #         )

# #         break


# # # =====================================================
# # # SAVE FINAL MODEL
# # # =====================================================
# # ema.apply_shadow()

# # torch.save(
# #     model.state_dict(),
# #     os.path.join(
# #         experiment_dir,
# #         "final_model.pth"
# #     )
# # )

# # ema.restore()

# # print(
# #     f"\nFinal model saved to:\n"
# #     f"{experiment_dir}"
# # )

# # print("\nTraining completed.")