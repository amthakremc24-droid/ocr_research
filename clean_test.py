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
from utils.safe_refiner import SafeRefiner


# =====================================================
# TOGGLE: word-frequency beam rescoring vs plain top-1 beam
# Set to False to instantly fall back to the original,
# already-verified decode() path (CAR 82.64% / WAR 60.70%).
# =====================================================
USE_RESCORING = True

RESCORE_LAMBDA = 0.3

RESCORE_TOP_N = 5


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
    beam_width=10
)

refiner = SafeRefiner()

print(
    f"\nDecoding mode: "
    f"{'RESCORED (lambda=' + str(RESCORE_LAMBDA) + ', top_n=' + str(RESCORE_TOP_N) + ')' if USE_RESCORING else 'PLAIN TOP-1 BEAM'}"
)


# =====================================================
# MODEL
# =====================================================
model = OCRModel(
    num_classes=99
).to(device)

# =====================================================
# IMPORTANT: UPDATE THIS PATH AFTER RETRAINING
# =====================================================
model_path = (
    "/home/mca/anushri_research_paper/"
    "project/gated2/a_new_work/"
    "experiments/convnext_hybrid_final/"
    "run_20260701_222150/"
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

# Rescored runs write to a SEPARATE file so your original
# prediction_results.csv (CAR 82.64% / WAR 60.70%) is never
# overwritten — you can always fall back to it.
csv_filename = (
    "prediction_results_rescored.csv"
    if USE_RESCORING
    else "prediction_results.csv"
)

csv_path = os.path.join(
    results_dir,
    csv_filename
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
        "REFINED",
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

total_char_edit_distance = 0

total_cer = 0

total_wer = 0


# =====================================================
# TEST LOOP
# =====================================================
with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)

        # =================================================
        # ORIGINAL (base width = 384, matches IMG_WIDTH)
        # =================================================
        logits1 = model(images)

        # =================================================
        # TTA - WIDER
        # =================================================
        images_wide = F.interpolate(
            images,
            size=(64, 420),
            mode='bilinear',
            align_corners=False
        )

        images_wide = F.interpolate(
            images_wide,
            size=(64, 384),
            mode='bilinear',
            align_corners=False
        )

        logits2 = model(images_wide)

        # =================================================
        # TTA - NARROWER
        # =================================================
        images_narrow = F.interpolate(
            images,
            size=(64, 330),
            mode='bilinear',
            align_corners=False
        )

        images_narrow = F.interpolate(
            images_narrow,
            size=(64, 384),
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
        # DECODE (plain top-1 beam OR word-freq rescored)
        # =================================================
        if USE_RESCORING:

            preds, confidences = decoder.decode_rescored(
                logits,
                lambda_weight=RESCORE_LAMBDA,
                top_n=RESCORE_TOP_N
            )

        else:

            preds, confidences = decoder.decode(
                logits
            )

        # =================================================
        # SAFE REFINEMENT
        # =================================================
        refined_preds = refiner.refine_sentence(
            preds,
            confidences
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

            gt = gt.strip().lower()

            pred = pred.strip().lower()

            refined_pred = refined_pred.strip().lower()

            total_words += 1

            if gt == refined_pred:

                correct_words += 1

            edit_dist = levenshtein_distance(
                gt,
                refined_pred
            )

            total_char_edit_distance += edit_dist

            total_chars += len(gt)

            if len(gt) > 0:

                total_cer += (
                    edit_dist / len(gt)
                )

            if gt != refined_pred:

                total_wer += 1

            print(f"\nGT       : {gt}")

            print(f"OCR      : {pred}")

            print(f"REFINED  : {refined_pred}")

            print(
                f"CONF     : {conf:.4f}"
            )

            print("-" * 60)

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
CER = (
    100 * total_char_edit_distance / total_chars
)

CAR = 100 - CER

WAR = (
    100 * correct_words / total_words
)

WER = (
    100 * total_wer / total_words
)


# =====================================================
# PRINT FINAL RESULTS
# =====================================================
print("\n========== FINAL RESULTS ==========")

print(
    f"\nMode: "
    f"{'RESCORED' if USE_RESCORING else 'PLAIN TOP-1 BEAM'}"
)

print(f"\nCAR : {CAR:.2f}%")

print(f"WAR : {WAR:.2f}%")

print(f"CER : {CER:.2f}%")

print(f"WER : {WER:.2f}%")

print(
    f"\nCSV Saved At:\n{csv_path}"
)