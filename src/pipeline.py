# src/pipeline.py
import torch
import torchvision.transforms as transforms
from PIL import Image

import sys
import os

# Dynamically append the parent (root) directory to Python's module search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
from model import build_prototype_model
from detection import run_object_detection

# Load our trained Step 1 classifier weights globally
classifier = build_prototype_model()
classifier.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
classifier.eval()

# Hardcoded category mapping matching your subfolder order
CLASSES = ['cloth_distribution', 'education', 'food_distribution', 'sanitary_campaign']

def verify_ngo_event(image_path):
    # --- STEP 1: RUN EVENT CLASSIFIER ---
    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(img).unsqueeze(0).to(config.DEVICE)
    
    with torch.no_grad():
        outputs = classifier(img_tensor)
        _, predicted_idx = torch.max(outputs, 1)
        predicted_class = CLASSES[predicted_idx.item()]

    # --- STEP 2: RUN YOLO DETECTION ---
    detected_objects = run_object_detection(image_path, save_output=False)

    # --- RULES-BASED VERIFICATION SCORE MATRIX ---
    verification_score = 50  # Base score just for a successful classification
    reasons = [f"Event classified confidently as '{predicted_class}'."]

    # Check for basic human presence (crucial for any NGO drive)
    if 'person' in detected_objects:
        people_count = detected_objects['person']
        if people_count >= 3:
            verification_score += 30
            reasons.append(f"Strong validation: Crowds/beneficiaries detected ({people_count} people).")
        else:
            verification_score += 15
            reasons.append(f"Minor validation: Small human presence detected ({people_count} person/people).")
    else:
        verification_score -= 20
        reasons.append("Risk Warning: No people detected in the event photograph.")

    # Contextual check matches
    if predicted_class == "education" and ('book' in detected_objects or 'chair' in detected_objects or 'tv' in detected_objects):
        verification_score += 20
        reasons.append("Context Match: Learning items/environment validated.")
    elif predicted_class == "food_distribution" and ('bowl' in detected_objects or 'cup' in detected_objects or 'dining table' in detected_objects):
        verification_score += 20
        reasons.append("Context Match: Food distribution infrastructure validated.")

    # Bound score between 0 and 100
    verification_score = max(0, min(100, verification_score))
    
    return {
        "predicted_event": predicted_class,
        "verification_score": verification_score,
        "detected_objects": detected_objects,
        "status_breakdown": reasons
    }