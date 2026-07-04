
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
# DATA PATHS
# -------------------------
paths = [

    "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/train",
    "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/valid"

]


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
# CSV FILE
# -------------------------
csv_file = open(
    "large_ocr_correction_dataset.csv",
    "w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "ocr_output",
    "ground_truth"
])


# -------------------------
# GENERATE DATA
# -------------------------
total_pairs = 0

with torch.no_grad():

    for data_path in paths:

        print(f"\nProcessing: {data_path}")

        dataset = LMDBDataset(
            data_path,
            transform=valid_transform
        )

        loader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            collate_fn=OCRCollateFn()
        )

        for batch_idx, (images, labels) in enumerate(loader):

            images = images.to(device)

            logits = model(images)

            preds, confidences = decoder.decode(logits)

            for gt, pred, conf in zip(
                labels,
                preds,
                confidences
            ):

                # keep only mistakes
                if gt != pred:

                    writer.writerow([
                        pred,
                        gt
                    ])

                    total_pairs += 1

                    print(f"[{total_pairs}]")

                    print(f"OCR : {pred}")

                    print(f"GT  : {gt}")

                    print("-" * 40)

print("\nTOTAL PAIRS GENERATED:")
print(total_pairs)

csv_file.close()

print("\nSaved:")
print("large_ocr_correction_dataset.csv")
