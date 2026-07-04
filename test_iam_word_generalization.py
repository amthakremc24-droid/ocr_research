from datasets import load_dataset
import editdistance
import torch

# --- Load your GNHK-trained model ---
model = load_gnhk_model("checkpoints/gnhk_best.pth")  # replace with your actual loader
model.eval()

# --- Stream IAM word-level test set ---
ds = load_dataset("priyank-m/IAM_words_text_recognition", split="test", streaming=True)

NUM_SAMPLES = 500  # bump up later once this works end-to-end

predictions, ground_truths = [], []

for i, sample in enumerate(ds):
    if i >= NUM_SAMPLES:
        break

    image = sample["image"]      # PIL image, in memory only
    gt_text = sample["text"]

    img_tensor = preprocess_image(image)   # reuse your exact GNHK preprocessing
    with torch.no_grad():
        pred_text = model.predict(img_tensor)  # replace with your actual inference call

    predictions.append(pred_text)
    ground_truths.append(gt_text)

    if i % 50 == 0:
        print(f"Processed {i}/{NUM_SAMPLES}  |  GT: '{gt_text}'  Pred: '{pred_text}'")

# --- Compute CAR / WAR ---
def compute_car_war(preds, gts):
    total_cer, correct = 0, 0
    for pred, gt in zip(preds, gts):
        cer = editdistance.eval(pred, gt) / max(len(gt), 1)
        total_cer += cer
        if pred.strip() == gt.strip():
            correct += 1
    car = 1 - (total_cer / len(preds))
    war = correct / len(preds)
    return car, war

car, war = compute_car_war(predictions, ground_truths)
print(f"\nFinal results on IAM word-level (n={len(predictions)}):")
print(f"CAR: {car:.4f}")
print(f"WAR: {war:.4f}")