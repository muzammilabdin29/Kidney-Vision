import os
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import torch.nn as nn
import torch.optim as optim

# ================= Configuration =================
TRAIN_IMG_DIR = r"c:\Users\muzam\Downloads\KidneyVision\archive\kidney stone data\train\images"
TRAIN_LBL_DIR = r"c:\Users\muzam\Downloads\KidneyVision\archive\kidney stone data\train\labels"
SAVE_PATH = r"c:\Users\muzam\Downloads\KidneyVision\backend\unet_kidney_stone.pth"

EPOCHS = 5  # Reduced to 5 for faster local training
BATCH_SIZE = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("="*60)
print(f"Starting Local Training on: {DEVICE.upper()}")
if DEVICE == "cpu":
    print("⚠️ WARNING: You are training on a CPU. This may take a long time (30+ minutes).")
    print("If you have a Google Colab notebook, it is highly recommended to train there")
    print("and simply download the 'unet_kidney_stone.pth' file to this backend folder.")
print("="*60)

# ================= Dataset =================
class KidneyDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, transform=None):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.transform = transform
        self.images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        lbl_path = os.path.join(self.lbl_dir, img_name.replace('.jpg', '.txt').replace('.png', '.txt'))
        mask = np.zeros((h, w), dtype=np.float32)

        if os.path.exists(lbl_path):
            with open(lbl_path, 'r') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5:
                        _, xc, yc, bw, bh = map(float, parts[:5])
                        x1 = max(0, int((xc - bw/2) * w))
                        y1 = max(0, int((yc - bh/2) * h))
                        x2 = min(w, int((xc + bw/2) * w))
                        y2 = min(h, int((yc + bh/2) * h))
                        mask[y1:y2, x1:x2] = 1.0

        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img = aug['image']
            mask = aug['mask']

        return img, mask.unsqueeze(0)

transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(),
    ToTensorV2()
])

train_dataset = KidneyDataset(TRAIN_IMG_DIR, TRAIN_LBL_DIR, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ================= Model =================
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ================= Training Loop =================
print(f"Training started for {EPOCHS} epochs with {len(train_dataset)} images...")

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for batch_idx, (images, masks) in enumerate(train_loader):
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
        # Print progress every 50 batches
        if (batch_idx + 1) % 50 == 0:
            print(f"  Epoch [{epoch+1}/{EPOCHS}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    avg_loss = epoch_loss / len(train_loader)
    print(f"✅ Epoch [{epoch+1}/{EPOCHS}] Complete. Average Loss: {avg_loss:.4f}")

# ================= Save Weights =================
torch.save(model.state_dict(), SAVE_PATH)
print("="*60)
print(f"🎉 SUCCESS! Model weights saved directly to: {SAVE_PATH}")
print("You can now run 'python test_evaluation.py' and your FastAPI app!")
print("="*60)
