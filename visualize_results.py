
import os

import torch

from torch.utils.data import DataLoader

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

import torchvision.transforms.functional as TF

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
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -------------------------
# SAVE DIRECTORY
# -------------------------
save_dir = "results/comparison"

os.makedirs(save_dir, exist_ok=True)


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
    batch_size=1,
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

print("Model loaded successfully.")


# -------------------------
# FONT
# -------------------------
try:
    font = ImageFont.truetype(
        "arial.ttf",
        18
    )

except:
    font = ImageFont.load_default()


# -------------------------
# VISUALIZATION LOOP
# -------------------------
with torch.no_grad():

    for idx, (images, labels) in enumerate(loader):

        images = images.to(device)

        logits = model(images)

        preds = decoder.decode(logits)

        pred = preds[0]

        gt = labels[0]

        # -------------------------
        # Convert tensor to image
        # -------------------------
        image_tensor = images[0].cpu()

        image_tensor = (
            image_tensor + 1
        ) / 2

        pil_image = TF.to_pil_image(image_tensor)

        # enlarge image
        pil_image = pil_image.resize(
            (512, 128)
        )

        # -------------------------
        # Create canvas
        # -------------------------
        canvas = Image.new(
            "RGB",
            (700, 250),
            color=(255, 255, 255)
        )

        canvas.paste(
            pil_image,
            (20, 20)
        )

        draw = ImageDraw.Draw(canvas)

        # -------------------------
        # Draw text
        # -------------------------
        draw.text(
            (20, 170),
            f"Ground Truth : {gt}",
            fill=(0, 0, 0),
            font=font
        )

        draw.text(
            (20, 200),
            f"Prediction   : {pred}",
            fill=(255, 0, 0),
            font=font
        )

        # -------------------------
        # Save image
        # -------------------------
        save_path = os.path.join(
            save_dir,
            f"sample_{idx}.png"
        )

        canvas.save(save_path)

        print(
            f"Saved: {save_path}"
        )

        # save first 30 samples
        if idx == 29:
            break


print("\nVisualization completed.")

