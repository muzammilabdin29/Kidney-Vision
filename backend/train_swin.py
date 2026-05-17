"""
Swin-UNet Training Script for Kidney Stone Segmentation
========================================================
Trains smp.Unet with a Swin Transformer (timm) encoder.

Requirements:
    pip install timm einops

Run:
    python train_swin.py
"""
import os, cv2, torch, numpy as np, sys
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import torch.nn as nn, torch.optim as optim

# ── Config ──────────────────────────────────────────────────────────────────
IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    # Google Colab Paths
    # We recommend uploading your dataset as a ZIP to Colab and extracting it to /content/dataset
    # Or, you can mount Google Drive and point BASE_DIR to your Drive folder.
    BASE_DIR = '/content/KidneyVision'
    TRAIN_IMG_DIR = os.path.join(BASE_DIR, "archive/kidney stone data/train/images")
    TRAIN_LBL_DIR = os.path.join(BASE_DIR, "archive/kidney stone data/train/labels")
    SAVE_PATH     = os.path.join(BASE_DIR, "backend/swin_unet_kidney_stone.pth")
else:
    # Local Windows Paths
    BASE_DIR = r"c:\Users\muzam\Downloads\KidneyVision"
    TRAIN_IMG_DIR = os.path.join(BASE_DIR, r"archive\kidney stone data\train\images")
    TRAIN_LBL_DIR = os.path.join(BASE_DIR, r"archive\kidney stone data\train\labels")
    SAVE_PATH     = os.path.join(BASE_DIR, r"backend\swin_unet_kidney_stone.pth")

# Ensure save directory exists
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

EPOCHS        = 10
BATCH_SIZE    = 4
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

print("="*60)
print(f"Swin-UNet Training on: {DEVICE.upper()}")
if DEVICE == "cpu":
    print("⚠️  CPU training is slow. GPU highly recommended.")
print("="*60)

# ── Dataset ──────────────────────────────────────────────────────────────────
class KidneyDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, transform=None):
        self.img_dir   = img_dir
        self.lbl_dir   = lbl_dir
        self.transform = transform
        self.images    = [f for f in os.listdir(img_dir) if f.endswith(('.jpg','.png'))]

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        name     = self.images[idx]
        img      = cv2.imread(os.path.join(self.img_dir, name))
        img      = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w     = img.shape[:2]
        mask     = np.zeros((h, w), dtype=np.float32)
        lbl_path = os.path.join(self.lbl_dir, name.replace('.jpg','.txt').replace('.png','.txt'))
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5:
                        _, xc, yc, bw, bh = map(float, parts[:5])
                        x1 = max(0, int((xc-bw/2)*w)); y1 = max(0, int((yc-bh/2)*h))
                        x2 = min(w, int((xc+bw/2)*w)); y2 = min(h, int((yc+bh/2)*h))
                        mask[y1:y2, x1:x2] = 1.0
        if self.transform:
            aug  = self.transform(image=img, mask=mask)
            img  = aug['image'];  mask = aug['mask']
        return img, mask.unsqueeze(0)

transform = A.Compose([A.Resize(224, 224), A.Normalize(), ToTensorV2()])

train_ds  = KidneyDataset(TRAIN_IMG_DIR, TRAIN_LBL_DIR, transform)
train_dl  = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

# ── Model ────────────────────────────────────────────────────────────────────
model = smp.Unet(
    encoder_name="mit_b1",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ── Training Loop ────────────────────────────────────────────────────────────
print(f"Training {EPOCHS} epochs, {len(train_ds)} images...")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for i, (imgs, masks) in enumerate(train_dl):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), masks)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        if (i+1) % 50 == 0:
            print(f"  Epoch [{epoch+1}/{EPOCHS}] Batch [{i+1}/{len(train_dl)}] Loss: {loss.item():.4f}")
    scheduler.step()
    print(f"✅ Epoch [{epoch+1}/{EPOCHS}] Avg Loss: {epoch_loss/len(train_dl):.4f}")

torch.save(model.state_dict(), SAVE_PATH)
print("="*60)
print(f"🎉 Swin-UNet weights saved to: {SAVE_PATH}")
print("Restart the FastAPI server to use the trained weights.")
print("="*60)

if IN_COLAB:
    from google.colab import files
    print("Downloading the model file to your local machine...")
    files.download(SAVE_PATH)
