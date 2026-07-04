
import torch

from torch.utils.data import DataLoader

from dataset.lmdb_dataset import LMDBDataset
from dataset.transforms import valid_transform
from dataset.collate_fn import OCRCollateFn

from models.ocr_model import OCRModel

from utils.tokenizer import Tokenizer
from utils.ctc_decode import CTCGreedyDecoder
from utils.transformer_refiner import TransformerRefiner


# -------------------------
# DEVICE
# -------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


# -------------------------
# VALID DATASET
# -------------------------
# valid_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/valid"
test_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/test"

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

refiner = TransformerRefiner()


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


# -------------------------
# LEVENSHTEIN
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
before_correct = 0
after_correct = 0

total = 0


# -------------------------
# VALIDATION
# -------------------------
with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)

        logits = model(images)

        preds, confidences = decoder.decode(logits)

        for gt, pred in zip(labels, preds):

            refined = refiner.refine(pred)

            total += 1

            # before T5
            if gt == pred:
                before_correct += 1

            # after T5
            if gt == refined:
                after_correct += 1

            # print examples
            print(f"GT       : {gt}")

            print(f"OCR      : {pred}")

            print(f"T5 FIXED : {refined}")

            print("-" * 50)

        


# -------------------------
# RESULTS
# -------------------------
before_acc = 100 * before_correct / total

after_acc = 100 * after_correct / total


print("\n========== RESULTS ==========")

print(f"Before T5 WAR : {before_acc:.2f}%")

print(f"After  T5 WAR : {after_acc:.2f}%")
