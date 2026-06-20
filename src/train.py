# src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
import config
from dataset import get_data_loaders
from model import build_prototype_model

def train_prototype():
    train_loader, val_loader, class_names = get_data_loaders()
    print(f"Detected Target NGO Classes: {class_names}")
    
    model = build_prototype_model()
    criterion = nn.CrossEntropyLoss()
    
    # Optimize ONLY the newly replaced final linear layer parameters
    optimizer = optim.Adam(model.fc.parameters(), lr=config.LEARNING_RATE)
    
    print(f"Starting training on device: {config.DEVICE}...")
    
    for epoch in range(config.EPOCHS):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch [{epoch+1}/{config.EPOCHS}] - Structural Loss: {epoch_loss:.4f}")
        
    # Save the prototype state weights
    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"Prototype successfully saved to {config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_prototype()