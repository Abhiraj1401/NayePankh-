# src/model.py
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

import sys
import os

# Dynamically append the parent (root) directory to Python's module search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config

def build_prototype_model():
    # Load pre-trained weights
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    
    # Freeze the feature extractor backbone parameters
    for param in model.parameters():
        param.requires_grad = False
        
    # Extract the number of input features going into the original FC layer
    num_features = model.fc.in_features
    
    # Structurally replace the final layer with our 4-class head
    model.fc = nn.Linear(num_features, config.NUM_CLASSES)
    
    return model.to(config.DEVICE)