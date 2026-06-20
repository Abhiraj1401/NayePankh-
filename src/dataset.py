# src/dataset.py
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import config

def get_data_loaders():
    # Structural normalization & slight augmentation for training
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Validation only needs sizing and normalization
    val_transforms = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Automatically load data based on folder tree structures
    train_dataset = datasets.ImageFolder(root=config.TRAIN_DIR, transform=train_transforms)
    val_dataset = datasets.ImageFolder(root=config.VAL_DIR, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, train_dataset.classes