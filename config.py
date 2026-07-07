import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
HR_DIR = os.path.join(DATASET_DIR, "HR")
LR_DIR = os.path.join(DATASET_DIR, "LR")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# We expect the user to put images into HR_DIR.
# The system will automatically generate LR_DIR if it's empty during processing.

# Training Hyperparameters
SCALE_FACTOR = 4
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 2e-4
PATCH_SIZE = 48  # The patch size of LR image (HR patch size will be 48 * 4 = 192)

# Evaluation/Validation Hyperparameters
VAL_BATCH_SIZE = 1

# Hardware (Explicitly detect GPU but user said they only have CPU)
# The user wants code to gracefully fallback and default to CPU.
# Using standard detection, which will resolve to "cpu" if no cuda is found.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Pre-trained Weights Paths
PRETRAINED_WEIGHTS = {
    2: {
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x2.pth",
        "path": os.path.join(MODELS_DIR, "swinir_x2.pth")
    },
    4: {
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth",
        "path": os.path.join(MODELS_DIR, "swinir_x4.pth")
    }
}

# Create directories if they don't exist
os.makedirs(HR_DIR, exist_ok=True)
os.makedirs(LR_DIR, exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "val"), exist_ok=True)
os.makedirs(os.path.join(DATASET_DIR, "test"), exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
