import csv
import sys
import os


# =====================================================
# USAGE
# python error_breakdown.py [path_to_csv]
# defaults to analysis_results/prediction_results.csv
# =====================================================
csv_path = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "analysis_results/prediction_results.csv"
)

if not os.path.exists(csv_path):
    print(f"File not found: {csv_path}")
    sys.exit(1)


# =====================================================
# LOAD
# =====================================================
with open(csv_path, newline="", encoding="utf-8") as f:
    reader = list(csv.DictReader(f, fieldnames=["GT", "OCR", "REFINED", "CONFIDENCE", "CORRECT"]))

# handle both old ("FINAL") and new ("REFINED") column names
pred_col = "REFINED" if "REFINED" in reader[0] else "FINAL"

wrong = [
    r for r in reader
    if r["CORRECT"].strip().lower() == "false"]

total = len(reader)
total_wrong = len(wrong)


# =====================================================
# CATEGORIZE ERRORS
# =====================================================
repeat_collapse = 0
confusable_swap = 0
length_mismatch = 0
other = 0

repeat_collapse_examples = []
confusable_swap_examples = []
length_mismatch_examples = []
other_examples = []


def is_repeat_collapse(gt, pred):
    """
    Checks if pred could be gt with exactly one
    consecutive duplicate letter removed.
    e.g. small -> smal, beginning -> begining
    """
    if len(gt) - len(pred) != 1:
        return False
    for i in range(len(gt) - 1):
        if gt[i] == gt[i + 1]:
            candidate = gt[:i] + gt[i + 1:]
            if candidate == pred:
                return True
    return False


for r in wrong:
    gt = r["GT"].strip().lower()
    pred = r[pred_col].strip().lower()

    if is_repeat_collapse(gt, pred):
        repeat_collapse += 1
        if len(repeat_collapse_examples) < 8:
            repeat_collapse_examples.append((gt, pred))
        continue

    if len(gt) == len(pred):
        diff = sum(1 for a, b in zip(gt, pred) if a != b)
        if diff <= 2:
            confusable_swap += 1
            if len(confusable_swap_examples) < 8:
                confusable_swap_examples.append((gt, pred))
            continue
        else:
            other += 1
            if len(other_examples) < 8:
                other_examples.append((gt, pred))
            continue

    if abs(len(gt) - len(pred)) <= 2:
        length_mismatch += 1
        if len(length_mismatch_examples) < 8:
            length_mismatch_examples.append((gt, pred))
        continue

    other += 1
    if len(other_examples) < 8:
        other_examples.append((gt, pred))


# =====================================================
# PRINT REPORT
# =====================================================
def pct(n):
    return f"{100 * n / total_wrong:.1f}%" if total_wrong else "0.0%"


print("=" * 60)
print(f"FILE: {csv_path}")
print("=" * 60)

print(f"\nTotal predictions : {total}")
print(f"Total wrong        : {total_wrong}")
print(f"Total correct      : {total - total_wrong}")
print(f"Current WAR (raw)  : {100 * (total - total_wrong) / total:.2f}%")

print("\n" + "-" * 60)
print("ERROR BREAKDOWN")
print("-" * 60)

print(f"\n1. Repeat-letter collapse (CTC T bottleneck):")
print(f"   Count: {repeat_collapse}  ({pct(repeat_collapse)} of all errors)")
for gt, pred in repeat_collapse_examples:
    print(f"     {gt:20s} -> {pred}")

print(f"\n2. Confusable char-swap (visual similarity, same length):")
print(f"   Count: {confusable_swap}  ({pct(confusable_swap)} of all errors)")
for gt, pred in confusable_swap_examples:
    print(f"     {gt:20s} -> {pred}")

print(f"\n3. Length mismatch (drop/insert, not pure repeat):")
print(f"   Count: {length_mismatch}  ({pct(length_mismatch)} of all errors)")
for gt, pred in length_mismatch_examples:
    print(f"     {gt:20s} -> {pred}")

print(f"\n4. Other / large mismatch:")
print(f"   Count: {other}  ({pct(other)} of all errors)")
for gt, pred in other_examples:
    print(f"     {gt:20s} -> {pred}")

print("\n" + "=" * 60)
print("RECOMMENDATION")
print("=" * 60)

biggest = max(
    [
        ("repeat_collapse", repeat_collapse),
        ("confusable_swap", confusable_swap),
        ("length_mismatch", length_mismatch),
        ("other", other),
    ],
    key=lambda x: x[1]
)

recommendations = {
    "repeat_collapse": "T is still too small for your longest words. "
                        "Increase IMG_WIDTH further (384 -> 512) and re-verify T "
                        "with quick_check.py before retraining again.",
    "confusable_swap": "Add ElasticTransform augmentation to train_transform "
                        "(Step 2 in the accuracy roadmap) to reduce visual "
                        "confusability errors.",
    "length_mismatch": "Add CTC blank entropy regularization to train.py "
                        "(Step 3 in the accuracy roadmap) to reduce spurious "
                        "character drops/insertions.",
    "other": "Errors are spread out / not dominated by one pattern. "
             "Consider beam search LM rescoring (Step 4) for broad gains, "
             "or manually inspect the 'other' examples above for a hidden pattern."
}

print(f"\nDominant error category: {biggest[0]}  ({biggest[1]} errors, {pct(biggest[1])})")
print(f"\n{recommendations[biggest[0]]}")
print()