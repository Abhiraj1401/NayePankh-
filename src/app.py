# src/app.py
from fastapi import FastAPI, UploadFile, File
import shutil
import os
from pipeline import verify_ngo_event

app = FastAPI(title="NayePankh Verification Engine API")

@app.post("/verify")
def verify_image(file: UploadFile = File(...)):
    # Safely save the uploaded bytes into a temporary local file
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # Run our scoring pipeline engine
        result = verify_ngo_event(temp_path)
    finally:
        # Cleanup file after processing
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    return result