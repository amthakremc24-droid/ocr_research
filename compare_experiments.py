
import pandas as pd


# =====================================================
# EXPERIMENT RESULTS
# =====================================================
experiments = [

    {
        "Experiment": "Baseline",
        "WAR": 0.0,
        "CAR": 0.0,
        "Notes": "Initial CRNN-style setup"
    },

    {
        "Experiment": "Augmentation V1",
        "WAR": 51.25,
        "CAR": 85.0,
        "Notes": "Added stronger augmentations"
    },

    {
        "Experiment": "Transformer V2",
        "WAR": 50.70,
        "CAR": 86.0,
        "Notes": "Positional encoding + deeper transformer"
    },

    {
        "Experiment": "Beam Search",
        "WAR": 0.0,
        "CAR": 0.0,
        "Notes": "Beam-search decoding"
    },

    {
        "Experiment": "EMA",
        "WAR": 0.0,
        "CAR": 0.0,
        "Notes": "EMA stabilization"
    },

    {
        "Experiment": "TTA",
        "WAR": 0.0,
        "CAR": 0.0,
        "Notes": "Test-time augmentation"
    }
]


# =====================================================
# DATAFRAME
# =====================================================
df = pd.DataFrame(experiments)

print("\n========== ABLATION TABLE ==========\n")

print(df.to_string(index=False))


# =====================================================
# SAVE CSV
# =====================================================
output_path = "analysis_results/ablation_table.csv"

df.to_csv(
    output_path,
    index=False
)

print(
    f"\nSaved ablation table:\n"
    f"{output_path}"
)

