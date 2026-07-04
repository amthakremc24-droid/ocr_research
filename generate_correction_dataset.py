
import csv
import torch

from torch.utils.data import DataLoader

from dataset.lmdb_dataset import LMDBDataset
from dataset.transforms import valid_transform
from dataset.collate_fn import OCRCollateFn

from models.ocr_model import OCRModel

from utils.tokenizer import Tokenizer
from utils.ctc_decode import CTCGreedyDecoder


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
valid_path = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/valid"

dataset = LMDBDataset(
    valid_path,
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
# CREATE CSV
# -------------------------
csv_file = open(
    "ocr_correction_dataset.csv",
    "w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "ocr_output",
    "ground_truth"
])


# -------------------------
# GENERATE PAIRS
# -------------------------
with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)

        logits = model(images)

        preds, confidences = decoder.decode(logits)

        for gt, pred, conf in zip(
            labels,
            preds,
            confidences
        ):

            # keep only incorrect predictions
            if gt != pred:

                writer.writerow([
                    pred,
                    gt
                ])

                print(f"OCR : {pred}")
                print(f"GT  : {gt}")
                print("-" * 40)

        # generate enough samples first
        if batch_idx == 100:

            break


csv_file.close()

print("\nDataset saved:")
print("ocr_correction_dataset.csv")

