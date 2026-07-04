
import pandas as pd

from collections import Counter


# =====================================================
# LOAD CSV
# =====================================================
csv_path = (
    "analysis_results/"
    "prediction_results.csv"
)

df = pd.read_csv(csv_path)

print("\nLoaded:", len(df), "samples")


# =====================================================
# COUNTERS
# =====================================================
correct_count = 0

substitution_errors = 0

insertion_errors = 0

deletion_errors = 0

high_conf_wrong = 0

low_conf_wrong = 0

semantic_near_match = 0


# =====================================================
# ANALYSIS
# =====================================================
for _, row in df.iterrows():

    gt = str(row["GT"])

    pred = str(row["FINAL"])

    conf = float(row["CONFIDENCE"])

    correct = row["CORRECT"]

    # ---------------------------------------------
    # CORRECT
    # ---------------------------------------------
    if correct:

        correct_count += 1

        continue

    # ---------------------------------------------
    # HIGH CONF WRONG
    # ---------------------------------------------
    if conf >= 0.90:

        high_conf_wrong += 1

    else:

        low_conf_wrong += 1

    # ---------------------------------------------
    # INSERTION
    # ---------------------------------------------
    if len(pred) > len(gt):

        insertion_errors += 1

    # ---------------------------------------------
    # DELETION
    # ---------------------------------------------
    elif len(pred) < len(gt):

        deletion_errors += 1

    # ---------------------------------------------
    # SUBSTITUTION
    # ---------------------------------------------
    else:

        substitution_errors += 1

    # ---------------------------------------------
    # SEMANTIC NEAR MATCH
    # ---------------------------------------------
    common_chars = 0

    min_len = min(len(gt), len(pred))

    for i in range(min_len):

        if gt[i] == pred[i]:

            common_chars += 1

    similarity = (
        common_chars / max(len(gt), 1)
    )

    if similarity >= 0.7:

        semantic_near_match += 1


# =====================================================
# TOTALS
# =====================================================
total = len(df)

wrong = total - correct_count


# =====================================================
# PRINT RESULTS
# =====================================================
print("\n========== ERROR ANALYSIS ==========")

print(f"\nTotal Samples        : {total}")

print(f"Correct Predictions  : {correct_count}")

print(f"Wrong Predictions    : {wrong}")

print(
    f"\nInsertion Errors     : "
    f"{insertion_errors}"
)

print(
    f"Deletion Errors      : "
    f"{deletion_errors}"
)

print(
    f"Substitution Errors  : "
    f"{substitution_errors}"
)

print(
    f"\nHigh Conf Wrong      : "
    f"{high_conf_wrong}"
)

print(
    f"Low Conf Wrong       : "
    f"{low_conf_wrong}"
)

print(
    f"\nSemantic Near Match  : "
    f"{semantic_near_match}"
)

# =====================================================
# PERCENTAGES
# =====================================================
if wrong > 0:

    print("\n========== PERCENTAGES ==========")

    print(
        f"\nInsertion % : "
        f"{100*insertion_errors/wrong:.2f}%"
    )

    print(
        f"Deletion %  : "
        f"{100*deletion_errors/wrong:.2f}%"
    )

    print(
        f"Substitute %: "
        f"{100*substitution_errors/wrong:.2f}%"
    )

    print(
        f"\nNear Match %: "
        f"{100*semantic_near_match/wrong:.2f}%"
    )
