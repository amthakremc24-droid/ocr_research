
import torch

from wordfreq import zipf_frequency

from torch.utils.data import DataLoader

from dataset.lmdb_dataset import LMDBDataset
from dataset.transforms import valid_transform
from dataset.collate_fn import OCRCollateFn

from models.ocr_model import OCRModel

from utils.tokenizer import Tokenizer
from utils.ctc_decode import CTCGreedyDecoder
from utils.context_refiner import ContextRefiner


# -------------------------
# DEVICE
# -------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -------------------------
# TEST PATH
# -------------------------
test_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/test"


# -------------------------
# DATASET
# -------------------------
dataset = LMDBDataset(
    test_path,
    transform=valid_transform
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=OCRCollateFn()
)


# -------------------------
# TOKENIZER
# -------------------------
tokenizer = Tokenizer()

decoder = CTCGreedyDecoder(tokenizer)

context_refiner = ContextRefiner()


# -------------------------
# MODEL
# -------------------------
model = OCRModel(
    num_classes=99
).to(device)

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=device
    )
)

model.eval()

print("\nModel loaded successfully.\n")


# =====================================================
# HYBRID CORRECTION
# =====================================================
def hybrid_correction(
    ocr_text,
    refined_text,
    confidence,
    threshold=0.90
):

    ocr_text = ocr_text.strip()

    refined_text = refined_text.strip()

    # -------------------------
    # KEEP HIGH CONF OCR
    # -------------------------
    if confidence >= threshold:

        return ocr_text

    # -------------------------
    # KEEP NUMBERS / SYMBOLS
    # -------------------------
    if any(char.isdigit() for char in ocr_text):

        return ocr_text

    # -------------------------
    # DICTIONARY SCORES
    # -------------------------
    ocr_score = zipf_frequency(
        ocr_text.lower(),
        "en"
    )

    refined_score = zipf_frequency(
        refined_text.lower(),
        "en"
    )

    # -------------------------
    # KEEP OCR IF BETTER
    # -------------------------
    if ocr_score >= refined_score:

        return ocr_text

    # -------------------------
    # OTHERWISE USE REFINED
    # -------------------------
    return refined_text


# -------------------------
# LEVENSHTEIN DISTANCE
# -------------------------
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


# -------------------------
# METRICS
# -------------------------
total_words = 0

correct_words = 0

total_chars = 0

correct_chars = 0

total_cer = 0

total_wer = 0

before_t5_correct = 0


# =====================================================
# VALIDATION
# =====================================================
with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)

        logits = model(images)

        preds, confidences = decoder.decode(logits)

        # -------------------------
        # CONTEXT REFINEMENT
        # -------------------------
        refined_preds = context_refiner.refine_sentence(
            preds
        )

        # -------------------------
        # LOOP
        # -------------------------
        for gt, pred, refined_pred, conf in zip(
            labels,
            preds,
            refined_preds,
            confidences
        ):

            # -------------------------
            # HYBRID FUSION
            # -------------------------
            final_pred = hybrid_correction(
                pred,
                refined_pred,
                conf
            )

            total_words += 1

            # -------------------------
            # BEFORE T5 WAR
            # -------------------------
            if gt == pred:

                before_t5_correct += 1

            # -------------------------
            # FINAL WAR
            # -------------------------
            if gt == final_pred:

                correct_words += 1

            # -------------------------
            # CHARACTER ACCURACY
            # -------------------------
            min_len = min(
                len(gt),
                len(final_pred)
            )

            char_correct = 0

            for i in range(min_len):

                if gt[i] == final_pred[i]:

                    char_correct += 1

            correct_chars += char_correct

            total_chars += len(gt)

            # -------------------------
            # CER
            # -------------------------
            cer_dist = levenshtein_distance(
                gt,
                final_pred
            )

            if len(gt) > 0:

                total_cer += cer_dist / len(gt)

            # -------------------------
            # WER
            # -------------------------
            if gt != final_pred:

                total_wer += 1

            # -------------------------
            # PRINT RESULTS
            # -------------------------
            print(f"GT         : {gt}")

            print(f"OCR        : {pred}")

            print(f"REFINED    : {refined_pred}")

            print(f"FINAL      : {final_pred}")

            print(f"CONF       : {conf:.4f}")

            print("-" * 60)


# =====================================================
# FINAL METRICS
# =====================================================
CAR = 100 * correct_chars / total_chars

WAR = 100 * correct_words / total_words

CER = 100 * total_cer / total_words

WER = 100 * total_wer / total_words

BEFORE_T5_WAR = (
    100 * before_t5_correct / total_words
)


# =====================================================
# PRINT FINAL METRICS
# =====================================================
print("\n========== RESULTS ==========")

print(
    f"Before Hybrid WAR : "
    f"{BEFORE_T5_WAR:.2f}%"
)

print(
    f"After Hybrid WAR  : "
    f"{WAR:.2f}%"
)

print(f"CAR : {CAR:.2f}%")

print(f"CER : {CER:.2f}%")

print(f"WER : {WER:.2f}%")

