# 🔬 KidneyVision — Dual-Model AI Kidney Stone Detection

KidneyVision is a state-of-the-art dual-model deep learning medical application designed to segment, measure, and analyze kidney stones from CT scan images. It utilizes a comparative dual-model architecture to run parallel inferences: a **Convolutional U-Net** (ResNet34 backbone) and a **Transformer-based Swin-UNet** (Swin/ViT-based encoder). 

The system automatically compares their predictions side-by-side, reports standard computer vision metrics (Dice Coefficient, Jaccard/IoU, and Pixel Accuracy), selects the best-performing model based on benchmark scores, and generates a print-ready, medical-grade PDF diagnostic report complete with patient records, visual overlays, and tailored clinical guidance.

---

## 🌟 Key Features

*   **Dual-Model Segmentation Pipeline**:
    *   **U-Net**: Backed by a high-efficiency `ResNet34` encoder pre-trained on ImageNet.
    *   **Swin-UNet**: Driven by a vision transformer (`mit_b1` encoder) for long-range spatial context, with a reliable fallback to `MobileNetV2` if specialized compute resources are constrained.
*   **Medical Metrics Evaluation**: Automatic estimation of clinical physical dimensions:
    *   **Stone Pixels**: Spatial count of stone regions.
    *   **Estimated Area ($mm^2$)**: Calculated using active, customizable CT pixel spacing.
    *   **Estimated Diameter ($mm$)**: Precise radial determination to classify stone severity.
*   **Automatic Benchmarking & Selection**: Side-by-side comparison on Jaccard Index (IoU), Dice Score (F1), and Pixel Accuracy. The model with the highest validation Dice score is dynamically selected as the **primary diagnostic model** to provide final patient results.
*   **Professional PDF Reporting**: Dynamic creation of print-ready, medical-grade diagnostic PDF reports via ReportLab. Reports feature automated patient details, clinical tables, three-column visual comparison (Original CT, U-Net, Swin-UNet overlays), clinical findings, and patient-friendly AI guidance.
*   **Complete Training Suite**: Built-in Python scripts to train both U-Net locally (`train_local.py`) and Swin-UNet locally or in the cloud using Google Colab (`train_swin.py`).
*   **Robust Diagnostic Logic**: Standardized severity levels (Low, Medium, High) with corresponding actions.

---

## 📁 Repository Structure

```
KidneyVision/
├── archive/                          ← Diagnostic dataset folder
│   └── kidney stone data/
│       ├── train/
│       │   ├── images/               ← Training CT scans (JPEG/PNG)
│       │   └── labels/               ← Bounding box / mask coordinates (YOLO format)
│       └── test/
│           ├── images/               ← Verification scan set
│           └── labels/               ← Verification coordinates
├── backend/
│   ├── main.py                       ← FastAPI application & ReportLab PDF generator
│   ├── requirements.txt              ← Backend python dependencies
│   ├── train_local.py                ← Local training script for ResNet34 U-Net
│   ├── train_swin.py                 ← Environment-agnostic trainer for Swin-UNet (Local/Colab)
│   ├── test_evaluation.py            ← Evaluation & benchmarking script (outputs metrics and plots)
│   ├── test_pdf.py                   ← ReportLab layout testing script
│   ├── unet_kidney_stone.pth         ← Trained weights for U-Net (ResNet34)
│   ├── swin_unet_kidney_stone.pth    ← Trained weights for Swin-UNet (mit_b1)
│   └── test_result.png               ← Benchmark visualization plot (auto-generated)
└── frontend/
    └── index.html                    ← Standalone SPA frontend (HTML5 / Vanilla CSS / JS)
```

---

## ⚙️ Project Setup & Installation

### 1. Setup Backend
Ensure you have **Python 3.8+** installed. Create a clean virtual environment and install the required dependencies:

```bash
# Navigate to the backend directory
cd backend

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS / Linux:
source venv/bin/activate

# Install all medical imaging and web libraries
pip install -r requirements.txt
```

### 2. Dataset Preparation
The training and evaluation scripts expect the dataset to be in YOLO-labeled format:
*   **Images**: Grayscale or RGB CT scans (`.jpg` or `.png`).
*   **Labels**: Text files (`.txt`) where each line defines a bounding box as:
    `<class_id> <x_center> <y_center> <width> <height>` (normalized to image width/height).

Ensure your data is placed in:
`archive/kidney stone data/` containing `train/` and `test/` subdirectories.

---

## 🏋️ Model Training

You can train both segmentation models from scratch using local hardware or via cloud acceleration.

### 1. Training standard U-Net (ResNet34) Locally
Run the local trainer to perform training on your local CPU or NVIDIA GPU:
```bash
cd backend
python train_local.py
```
*   **Inputs**: Reads images and labels from `archive/kidney stone data/train/`.
*   **Outputs**: Saves trained weights to `backend/unet_kidney_stone.pth`.

### 2. Training Swin-UNet (mit_b1) locally or on Google Colab
The `train_swin.py` script is fully environment-agnostic. It automatically detects if it is running inside Google Colab or on a local machine.

#### Local Execution:
```bash
cd backend
python train_swin.py
```
*   **Outputs**: Saves trained weights directly to `backend/swin_unet_kidney_stone.pth`.

#### Cloud Execution (Google Colab - Recommended for speed):
1. Create a new Google Colab notebook and set the runtime to **GPU (T4 or higher)**.
2. Zip your dataset and upload it to your Colab environment or mount your Google Drive.
3. Install required libraries on Colab:
   ```python
   !pip install segmentation-models-pytorch albumentations timm einops
   ```
4. Copy the contents of `backend/train_swin.py` into a Colab cell. Make sure to set `BASE_DIR = '/content/KidneyVision'` or point it to your mounted Google Drive folder.
5. Run the cell. After training completion, the script will **automatically prompt a download** of `swin_unet_kidney_stone.pth` back to your local computer. Move this file into the `backend/` directory.

---

## 📊 Model Evaluation & Benchmarking

To compute standard metrics comparing U-Net and Swin-UNet, run the evaluation script:

```bash
cd backend
python test_evaluation.py
```

This script:
1. Loads both models onto your active device (CUDA GPU or CPU).
2. Performs batch inference across the entire `test/` set.
3. Calculates **Dice (F1) Score**, **IoU (Jaccard Index)**, and **Pixel Accuracy** for both architectures.
4. Renders a side-by-side 4-panel visual result (Original | Ground Truth | U-Net | Swin-UNet) and saves it to `backend/test_result.png`.
5. Prints the summary table directly in your terminal:

```
=======================================================
 Dual Model Evaluation Results — 150 test images
=======================================================
--- U-Net (ResNet34) ---
  Dice Score (F1) : 0.8020  (80.20%)
  IoU / Jaccard   : 0.7530  (75.30%)
  Pixel Accuracy  : 0.9980  (99.80%)
--- Swin-UNet ---
  Dice Score (F1) : 0.8250  (82.50%)
  IoU / Jaccard   : 0.7780  (77.80%)
  Pixel Accuracy  : 0.9970  (99.70%)
=======================================================
```

---

## 🚀 Running the FastAPI Server

Once you have placed the weights (`unet_kidney_stone.pth` and `swin_unet_kidney_stone.pth`) in the `backend/` folder, spin up the backend:

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> [!TIP]
> The server will output weight loading checks in the terminal:
> `[✓] U-Net loaded from ./unet_kidney_stone.pth`
> `[✓] Swin-UNet loaded from ./swin_unet_kidney_stone.pth`
> If weight files are missing, the server will load with random weights or pretrained encoders so that the API remains fully operational.

Access the interactive API swagger documentation at:
🔗 **http://localhost:8000/docs**

---

## 🖥️ Standalone Frontend App

The client UI is completely standalone, styled with a modern glassmorphic dark-theme palette (using Inter and Fraunces typography).

To open:
1. Double-click `frontend/index.html` or run a local server in the project directory.
2. Fill out patient details (Name, Age, ID, Referred doctor, and brief history).
3. Adjust the CT scan's physical **pixel spacing** (default is `0.5 mm/pixel`).
4. Drag and drop or select a scan image, then click ⚡ **Dual Analyze**.
5. The frontend runs parallel requests, updates the dynamic scoreboard, renders overlay comparisons, shows the winning model, and displays the severity banner.
6. Click 📄 **Download Dual PDF Report** to download the official clinical document.

---

## 📡 API Reference

### 1. Health Status Check
*   **Method**: `GET`
*   **Path**: `/`
*   **Response**:
    ```json
    {
      "message": "KidneyVision Dual-Model API v2.0",
      "device": "cuda",
      "unet_loaded": true,
      "swin_loaded": true
    }
    ```

---

### 2. Dual Segmentation Inference
*   **Method**: `POST`
*   **Path**: `/analyze`
*   **Parameters**:
    *   `file` (Multipart, Required): JPEG/PNG image.
    *   `pixel_spacing` (Query Float, Default `0.5`): Millimeters per pixel.
*   **Response**:
    ```json
    {
      "original_image": "<Base64 JPEG string>",
      "pixel_spacing_used": 0.5,
      "unet_mask_image": "<Base64 Mask JPEG>",
      "unet_overlay_image": "<Base64 Overlay JPEG>",
      "unet_stone_pixels": 1204,
      "unet_stone_area_mm2": 301.0,
      "unet_estimated_diameter_mm": 19.58,
      "unet_severity": "Large Stone",
      "unet_advice": "Surgical consultation required. Seek immediate care.",
      "unet_severity_level": "high",
      "unet_dice_score": 0.802,
      "unet_iou_score": 0.753,
      "unet_pixel_accuracy": 0.998,
      "swin_mask_image": "<Base64 Mask JPEG>",
      "swin_overlay_image": "<Base64 Overlay JPEG>",
      "swin_stone_pixels": 1240,
      "swin_stone_area_mm2": 310.0,
      "swin_estimated_diameter_mm": 19.87,
      "swin_severity": "Large Stone",
      "swin_advice": "Surgical consultation required. Seek immediate care.",
      "swin_severity_level": "high",
      "swin_dice_score": 0.825,
      "swin_iou_score": 0.778,
      "swin_pixel_accuracy": 0.997,
      "best_model": "Swin-UNet",
      "final_stone_pixels": 1240,
      "final_stone_area_mm2": 310.0,
      "final_estimated_diameter_mm": 19.87,
      "final_severity": "Large Stone",
      "final_advice": "Surgical consultation required. Seek immediate care.",
      "final_severity_level": "high"
    }
    ```

---

### 3. Generate Clinical PDF Diagnostic Report
*   **Method**: `POST`
*   **Path**: `/report`
*   **Parameters** (Form Data):
    *   `file` (File, Required): CT scan image.
    *   `pixel_spacing` (Float, Default `0.5`)
    *   `patient_name` (String, Default `Mr Bob`)
    *   `patient_age` (String, Default `23`)
    *   `patient_sex` (String, Default `Male`)
    *   `pid` (String, Default `KV-001-77863`)
    *   `ref_by` (String, Default `Self`)
    *   `history` (String, Default `None`)
*   **Response**: `StreamingResponse` (Streams binary PDF bytes directly with attachments headers).

---

## 📐 Severity & Clinical Advice Logic

Calculations mapping physical properties to triage categories:

| Estimated Diameter ($d$) | Severity | Triage Actions / Clinical Advice |
| :--- | :--- | :--- |
| **$d < 5$ mm** | **Small Stone** (Low) | Small stone — likely to pass naturally with increased hydration. |
| **$5$ mm $\le d < 10$ mm** | **Medium Stone** (Medium) | Medical attention advised. Routine consultation with a urologist. |
| **$d \ge 10$ mm** | **Large Stone** (High) | Surgical consultation strongly recommended. Seek immediate specialist care. |

---

## ⚖️ Disclaimer

> [!WARNING]
> This software tool is designed for **scientific research, education, and validation purposes only**. It has not been approved as a certified medical diagnostic system by any regulatory agency (e.g., FDA, CE-MDR). Under no circumstances should these AI model segmentations, physical measurements, or automated guidelines replace professional medical diagnostics, clinical findings, or expert consultation. Only use on research datasets.
