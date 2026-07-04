
import os
import csv

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from dataset.lmdb_dataset import LMDBDataset
from dataset.transforms import valid_transform
from dataset.collate_fn import OCRCollateFn

from models.ocr_model import OCRModel

from utils.tokenizer import Tokenizer
from utils.ctc_decode import CTCGreedyDecoder
from utils.context_refiner import ContextRefiner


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
# TEST PATH
# =====================================================
test_path = (
    "/home/mca/anushri_research_paper/"
    "project/recognition/gnhk_lmdb/test"
)


# =====================================================
# DATASET
# =====================================================
dataset = LMDBDataset(
    test_path,
    transform=valid_transform
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=OCRCollateFn(),
    num_workers=2
)

print(
    f"\nTest Samples: {len(dataset)}"
)


# =====================================================
# TOKENIZER
# =====================================================
tokenizer = Tokenizer()

decoder = CTCGreedyDecoder(
    tokenizer,
    beam_width=5
)

context_refiner = ContextRefiner()


# =====================================================
# MODEL
# =====================================================
model = OCRModel(
    num_classes=99
).to(device)

model_path = (
    "/home/mca/anushri_research_paper/"
    "project/gated2/a_new_work/"
    "experiments/convnext_hybrid_final/"
    "run_20260701_122234/"
    "best_model.pth"
)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device
    )
)

model.eval()

print(
    f"\nLoaded model:\n{model_path}"
)


# =====================================================
# RESULTS DIRECTORY
# =====================================================
results_dir = "analysis_results"

os.makedirs(
    results_dir,
    exist_ok=True
)

csv_path = os.path.join(
    results_dir,
    "prediction_results.csv"
)

# =====================================================
# CSV HEADER
# =====================================================
with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "GT",
        "OCR",
        "FINAL",
        "CONFIDENCE",
        "CORRECT"
    ])


# =====================================================
# LEVENSHTEIN DISTANCE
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
# METRICS
# =====================================================
total_words = 0

correct_words = 0

total_chars = 0

correct_chars = 0

total_cer = 0

total_wer = 0


# =====================================================
# TEST LOOP
# =====================================================
with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)

        # =================================================
        # ORIGINAL
        # =================================================
        logits1 = model(images)

        # =================================================
        # WIDER
        # =================================================
        images_wide = F.interpolate(
            images,
            size=(64, 280),
            mode='bilinear',
            align_corners=False
        )

        images_wide = F.interpolate(
            images_wide,
            size=(64, 256),
            mode='bilinear',
            align_corners=False
        )

        logits2 = model(images_wide)

        # =================================================
        # NARROWER
        # =================================================
        images_narrow = F.interpolate(
            images,
            size=(64, 220),
            mode='bilinear',
            align_corners=False
        )

        images_narrow = F.interpolate(
            images_narrow,
            size=(64, 256),
            mode='bilinear',
            align_corners=False
        )

        logits3 = model(images_narrow)

        # =================================================
        # AVERAGE LOGITS
        # =================================================
        logits = (
            logits1
            + logits2
            + logits3
        ) / 3.0

        # =================================================
        # BEAM SEARCH DECODE
        # =================================================
        preds, confidences = decoder.decode(
            logits
        )

        # =================================================
        # CONTEXT REFINEMENT
        # =================================================
        refined_preds = (
            context_refiner.refine_sentence(
                preds,
                confidences
            )
        )

        # =================================================
        # LOOP
        # =================================================
        for gt, pred, refined_pred, conf in zip(
            labels,
            preds,
            refined_preds,
            confidences
        ):

            gt = gt.strip()

            pred = pred.strip()

            refined_pred = refined_pred.strip()
            gt = gt.lower()
            refined_pred = refined_pred.lower()

            total_words += 1

            # ---------------------------------------------
            # WORD ACCURACY
            # ---------------------------------------------
            if gt == refined_pred:

                correct_words += 1

            # ---------------------------------------------
            # CHARACTER ACCURACY
            # ---------------------------------------------
            min_len = min(
                len(gt),
                len(refined_pred)
            )

            char_correct = 0

            for i in range(min_len):

                if gt[i] == refined_pred[i]:

                    char_correct += 1

            correct_chars += char_correct

            total_chars += len(gt)

            # ---------------------------------------------
            # CER
            # ---------------------------------------------
            cer_dist = levenshtein_distance(
                gt,
                refined_pred
            )

            if len(gt) > 0:

                total_cer += (
                    cer_dist / len(gt)
                )

            # ---------------------------------------------
            # WER
            # ---------------------------------------------
            if gt != refined_pred:

                total_wer += 1

            # ---------------------------------------------
            # PRINT RESULTS
            # ---------------------------------------------
            print(f"\nGT       : {gt}")

            print(f"OCR      : {pred}")

            print(f"FINAL    : {refined_pred}")

            print(
                f"CONF     : {conf:.4f}"
            )

            print("-" * 60)

            # ---------------------------------------------
            # SAVE CSV
            # ---------------------------------------------
            with open(
                csv_path,
                "a",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.writer(f)

                writer.writerow([
                    gt,
                    pred,
                    refined_pred,
                    round(conf, 4),
                    gt == refined_pred
                ])


# =====================================================
# FINAL METRICS
# =====================================================
CAR = (
    100 * correct_chars / total_chars
)

WAR = (
    100 * correct_words / total_words
)

CER = (
    100 * total_cer / total_words
)

WER = (
    100 * total_wer / total_words
)


# =====================================================
# PRINT FINAL METRICS
# =====================================================
print("\n========== FINAL RESULTS ==========")

print(f"\nCAR : {CAR:.2f}%")

print(f"WAR : {WAR:.2f}%")

print(f"CER : {CER:.2f}%")

print(f"WER : {WER:.2f}%")

print(
    f"\nCSV Saved At:\n{csv_path}"
)

