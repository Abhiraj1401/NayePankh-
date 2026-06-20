# src/detection.py
from ultralytics import YOLO
import config

def run_object_detection(image_path, save_output=False):
    """
    Loads pre-trained YOLOv8, runs inference, and counts relevant objects.
    """
    # Load the lightweight Nano model (saves directly to models/ directory)
    model = YOLO("yolov8n.pt").to(config.DEVICE)
    
    # Run inference on the target image
    # stream=True handles memory efficiently
    results = model(image_path, save=save_output, project="runs/detect", name="prototype_predictions")
    
    detected_counts = {}
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get the class ID integer mapped to the box
            class_id = int(box.cls[0])
            # Resolve the human-readable string name (e.g., 'person', 'book')
            class_name = model.names[class_id]
            
            # Increment counts inside dictionary
            detected_counts[class_name] = detected_counts.get(class_name, 0) + 1
            
    return detected_counts

if __name__ == "__main__":
    # Test block to verify it runs via your terminal / Colab cell
    import sys
    if len(sys.argv) > 1:
        test_img = sys.argv[1]
        print(f"Running YOLOv8 validation on: {test_img}")
        counts = run_object_detection(test_img, save_output=True)
        print("Detected Objects Count Matrix:", counts)
    else:
        print("Please provide a path to a test image. Example: python3 detection.py test.jpg")