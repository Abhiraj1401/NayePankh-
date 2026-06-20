# NayePankh Foundation - Event Verification Engine 🚀

An automated, computer-vision-powered verification pipeline built for **NayePankh Foundation** to validate grassroots NGO field events (e.g., educational drives, food distributions, clothing donation camps, and sanitary campaigns). 

The engine processes event photographs to automatically determine the event category and count key indicators (like beneficiary presence and contextual items) to calculate an automated **Verification & Integrity Score (0–100%)**. This minimizes manual tracking errors and acts as automated proof-of-impact for donors.

---

## 📊 System Architecture & Core Pipeline

The verification engine executes a two-stage computer vision assessment when an image is processed:

1. **Step 1: Custom Event Classification (Deep Learning)**
   * Utilizes a fine-tuned, pre-trained **ResNet18** backbone architecture.
   * Classifies the photograph into one of four core operational focus areas: `cloth_distribution`, `education`, `food_distribution`, or `sanitary_campaign`.

2. **Step 2: Micro-Object Count Matrix (YOLOv8 Object Detection)**
   * Deploys a lightweight, highly accurate **YOLOv8** model instance.
   * Scans the environment to extract structural markers, counting people (`person`), furniture (`chair`, `dining table`), and teaching infrastructure (`tv`, `book`, `laptop`).

3. **Step 3: Rules-Based Scoring Matrix**
   * Combines predictions from both neural networks to evaluate situational context.
   * Dynamically adds or subtracts points based on beneficiary crowd size and whether the items found match the declared event setting.

---

## 📁 Repository Directory Structure

```text
nayepankh-verification/
│
├── data/                    # Dataset split variants (Ignored by Git)
│   ├── train/               # Lowercase, alphabetical training classes
│   └── val/                 # Verification checking subsets
│
├── models/                  # Heavy binary structural artifacts
│   └── classifier_prototype.pth  # Trained ResNet18 classifier weights
│
├── src/                     # Core application source logic
│   ├── app.py               # FastAPI application definition and server gateway
│   ├── dataset.py           # Custom PyTorch image preprocessing pipelines
│   ├── detection.py         # YOLOv8 object parser wrapper
│   ├── model.py             # ResNet18 structural layer configurations
│   └── pipeline.py          # Decision rule engine and multi-model aggregator
│
├── config.py                # Hyperparameters, paths, and environment settings
└── .gitignore               # System, cache, weight, and asset exclusions