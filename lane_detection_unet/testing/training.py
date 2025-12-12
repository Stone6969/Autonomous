# ============================================================
# UNet Lane Segmentation Training + Export (Kaggle Version)
# ============================================================

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import numpy as np

# ============================================================
# 1. Dataset Definition with Auto-Matching
# ============================================================

class LaneDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform

        img_files = sorted(os.listdir(img_dir))
        mask_files = sorted(os.listdir(mask_dir))

        img_bases = {os.path.splitext(f)[0] for f in img_files}
        mask_bases = {os.path.splitext(f)[0] for f in mask_files}
        common = sorted(list(img_bases & mask_bases))

        self.images = [f for f in img_files if os.path.splitext(f)[0] in common]
        self.masks = [f for f in mask_files if os.path.splitext(f)[0] in common]

        print(f"✅ Found {len(self.images)} matching image-mask pairs")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            img = self.transform(img)
            mask = self.transform(mask)

        return img, mask

# ============================================================
# 2. UNet Model Definition
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.final = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.final(d1))

# ============================================================
# 3. Training Configuration
# ============================================================

# Change these paths to match your Kaggle dataset
train_img_dir = "/kaggle/input/dataset/dataset.zip/train"
train_mask_dir = "/kaggle/input/dataset/dataset.zip/train_masks"
val_img_dir = "/kaggle/input/dataset/dataset.zip/val"
val_mask_dir = "/kaggle/input/dataset/dataset.zip/val_masks"

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

train_dataset = LaneDataset(train_img_dir, train_mask_dir, transform)
val_dataset = LaneDataset(val_img_dir, val_mask_dir, transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
num_epochs = 10

# ============================================================
# 4. Training Loop
# ============================================================

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        loss = criterion(preds, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}] - Training Loss: {avg_loss:.4f}")

# ============================================================
# 5. Save Model
# ============================================================

os.makedirs("/kaggle/working/checkpoints", exist_ok=True)
save_path = "/kaggle/working/checkpoints/unet_lane.pth"
torch.save(model.state_dict(), save_path)
print(f"✅ Model saved at: {save_path}")

# ============================================================
# 6. Export to TorchScript for Inference
# ============================================================

dummy_input = torch.randn(1, 3, 256, 256).to(device)
traced = torch.jit.trace(model, dummy_input)
torchscript_path = "/kaggle/working/unet_lane.pt"
traced.save(torchscript_path)
print(f"✅ TorchScript model exported: {torchscript_path}")

# ============================================================
# 7. Optional: Export to NCNN (if pnnx is installed)
# ============================================================

try:
    import pnnx
    pnnx.export(model, torchscript_path, dummy_input)
    print(f"✅ NCNN model exported to: /kaggle/working/")
except ImportError:
    print("⚠️ pnnx not installed — skipping NCNN export (install via pip if needed)")
