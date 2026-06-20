# config.py
import torch

# Dataset configurations
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
IMAGE_SIZE = 224
BATCH_SIZE = 4  

# Training hyperparameters
EPOCHS = 5
LEARNING_RATE = 0.001
NUM_CLASSES = 4

# Device hardware assignment
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "models/classifier_prototype.pth"