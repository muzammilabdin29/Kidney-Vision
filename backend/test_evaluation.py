import os
import cv2
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ================= Configuration =================
TEST_IMG_DIR = r"c:\Users\muzam\Downloads\KidneyVision\archive\kidney stone data\test\images"
TEST_LBL_DIR = r"c:\Users\muzam\Downloads\KidneyVision\archive\kidney stone data\test\labels"
UNET_MODEL_PATH   = r"c:\Users\muzam\Downloads\KidneyVision\backend\unet_kidney_stone.pth"
SWIN_MODEL_PATH   = r"c:\Users\muzam\Downloads\KidneyVision\backend\swin_unet_kidney_stone.pth"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PLOT    = r"c:\Users\muzam\Downloads\KidneyVision\backend\test_result.png"

# ================= Load Models =================
print(f"Loading models on {DEVICE}...")

# 1. U-Net (ResNet34)
unet_model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1
).to(DEVICE)

try:
    unet_model.load_state_dict(torch.load(UNET_MODEL_PATH, map_location=DEVICE))
    unet_model.eval()
    print("U-Net loaded successfully.")
except Exception as e:
    print(f"Failed to load U-Net from {UNET_MODEL_PATH}. Error: {e}")

# 2. Swin-UNet
try:
    swin_model = smp.Unet(
        encoder_name="mit_b1",
        encoder_weights=None,
        in_channels=3,
        classes=1
    ).to(DEVICE)
    if os.path.exists(SWIN_MODEL_PATH):
        swin_model.load_state_dict(torch.load(SWIN_MODEL_PATH, map_location=DEVICE))
        print("Swin-UNet loaded successfully.")
    else:
        print(f"Swin-UNet weights not found at {SWIN_MODEL_PATH}. Using random weights.")
    swin_model.eval()
except Exception as e:
    print(f"Failed to load Swin-UNet. Error: {e}")
    swin_model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights="imagenet", in_channels=3, classes=1).to(DEVICE)
    swin_model.eval()

transform_unet = A.Compose([
    A.Resize(256, 256),
    A.Normalize(),
    ToTensorV2()
])

transform_swin = A.Compose([
    A.Resize(224, 224),
    A.Normalize(),
    ToTensorV2()
])

def compute_metrics(pred, target):
    intersection = np.logical_and(target, pred).sum()
    union        = np.logical_or(target, pred).sum()

    denom_dice = pred.sum() + target.sum()
    dice = (2.0 * intersection) / denom_dice if denom_dice > 0 else (1.0 if intersection == 0 else 0.0)
    iou = intersection / union if union > 0 else (1.0 if intersection == 0 else 0.0)

    total_pixels   = pred.size
    correct_pixels = (pred == target).sum()
    pixel_acc      = correct_pixels / total_pixels if total_pixels > 0 else 0.0

    return dice, iou, pixel_acc

unet_metrics = {"dice": [], "iou": [], "pacc": []}
swin_metrics = {"dice": [], "iou": [], "pacc": []}

img_paths = glob.glob(os.path.join(TEST_IMG_DIR, "*"))
if not img_paths:
    print(f"No images found in {TEST_IMG_DIR}. Please check the path.")
    exit(1)

plot_img, plot_gt, plot_pred_unet, plot_pred_swin = None, None, None, None

print("Running evaluation on test dataset...")
for i, img_path in enumerate(img_paths):
    img = cv2.imread(img_path)
    if img is None: continue
    h, w = img.shape[:2]
    original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Ground Truth Label
    mask_gt = np.zeros((h, w), dtype=np.uint8)
    label_path = os.path.join(TEST_LBL_DIR, os.path.basename(img_path).replace(".jpg", ".txt").replace(".png", ".txt"))
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5:
                    _, xc, yc, bw, bh = map(float, parts[:5])
                    x1 = int((xc - bw/2) * w)
                    y1 = int((yc - bh/2) * h)
                    x2 = int((xc + bw/2) * w)
                    y2 = int((yc + bh/2) * h)
                    mask_gt[y1:y2, x1:x2] = 1
                    
    # Predict U-Net
    aug_u = transform_unet(image=original)
    input_tensor_u = aug_u["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_logits_u = unet_model(input_tensor_u)
    mask_pred_u = torch.sigmoid(pred_logits_u).squeeze().cpu().numpy()
    mask_pred_u = (mask_pred_u > 0.5).astype(np.uint8)
    mask_pred_u = cv2.resize(mask_pred_u, (w, h), interpolation=cv2.INTER_NEAREST)
    
    d, iou, pa = compute_metrics(mask_pred_u, mask_gt)
    unet_metrics["dice"].append(d)
    unet_metrics["iou"].append(iou)
    unet_metrics["pacc"].append(pa)

    # Predict Swin
    aug_s = transform_swin(image=original)
    input_tensor_s = aug_s["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_logits_s = swin_model(input_tensor_s)
    mask_pred_s = torch.sigmoid(pred_logits_s).squeeze().cpu().numpy()
    mask_pred_s = (mask_pred_s > 0.5).astype(np.uint8)
    mask_pred_s = cv2.resize(mask_pred_s, (w, h), interpolation=cv2.INTER_NEAREST)

    d, iou, pa = compute_metrics(mask_pred_s, mask_gt)
    swin_metrics["dice"].append(d)
    swin_metrics["iou"].append(iou)
    swin_metrics["pacc"].append(pa)

    if plot_img is None and np.sum(mask_gt) > 0:
        plot_img = original
        plot_gt = mask_gt
        plot_pred_unet = mask_pred_u
        plot_pred_swin = mask_pred_s

if plot_img is None:
    img_path = img_paths[0]
    plot_img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    plot_gt = np.zeros(plot_img.shape[:2], dtype=np.uint8)
    plot_pred_unet = np.zeros(plot_img.shape[:2], dtype=np.uint8)
    plot_pred_swin = np.zeros(plot_img.shape[:2], dtype=np.uint8)

def print_metrics(name, m):
    avg_d = np.mean(m["dice"]) if m["dice"] else 0.0
    avg_i = np.mean(m["iou"]) if m["iou"] else 0.0
    avg_p = np.mean(m["pacc"]) if m["pacc"] else 0.0
    print(f"--- {name} ---")
    print(f"  Dice Score (F1) : {avg_d:.4f}  ({avg_d*100:.2f}%)")
    print(f"  IoU / Jaccard   : {avg_i:.4f}  ({avg_i*100:.2f}%)")
    print(f"  Pixel Accuracy  : {avg_p:.4f}  ({avg_p*100:.2f}%)")

print("\n" + "="*55)
print(f" Dual Model Evaluation Results — {len(img_paths)} test images")
print("="*55)
print_metrics("U-Net (ResNet34)", unet_metrics)
print_metrics("Swin-UNet", swin_metrics)
print("="*55 + "\n")

# Visualization
def apply_overlay(img, mask, color):
    ov = img.copy()
    ov[mask == 1] = color
    res = cv2.addWeighted(img, 0.7, ov, 0.3, 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        cv2.rectangle(res, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
    return res

res_u = apply_overlay(plot_img, plot_pred_unet, [255, 50, 50])
res_s = apply_overlay(plot_img, plot_pred_swin, [50, 100, 255])

plt.figure(figsize=(20, 5))
plt.subplot(1, 4, 1)
plt.imshow(plot_img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(plot_gt, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(res_u)
plt.title("U-Net Prediction")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(res_s)
plt.title("Swin-UNet Prediction")
plt.axis("off")

plt.tight_layout()
plt.savefig(SAVE_PLOT, bbox_inches='tight')
print(f"Visual result (Original | Ground Truth | U-Net | Swin-UNet) saved to: {SAVE_PLOT}")
