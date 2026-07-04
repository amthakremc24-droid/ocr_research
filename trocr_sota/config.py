import torch


# =====================================================
# PATHS
# =====================================================
TRAIN_PATH = (
    "/home/mca/anushri_research_paper/"
    "project/recognition/gnhk_lmdb/train"
)

VALID_PATH = (
    "/home/mca/anushri_research_paper/"
    "project/recognition/gnhk_lmdb/valid"
)

TEST_PATH = (
    "/home/mca/anushri_research_paper/"
    "project/recognition/gnhk_lmdb/test"
)


# =====================================================
# MODEL
# =====================================================
MODEL_NAME = (
    "microsoft/trocr-base-handwritten"
)


# =====================================================
# TRAINING
# =====================================================
BATCH_SIZE = 8

EPOCHS = 30

LR = 1e-5

WEIGHT_DECAY = 1e-4

MAX_TARGET_LENGTH = 64

NUM_WORKERS = 4


# =====================================================
# DEVICE
# =====================================================
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =====================================================
# SAVE
# =====================================================
EXPERIMENT_DIR = "experiments/trocr_sota"