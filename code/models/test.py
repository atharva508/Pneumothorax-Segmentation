from simple_pneumothorax_dataset import create_swin_dataloaders
import sys, os
import torch

# Add project path if needed
sys.path.append(os.path.abspath("."))

DATA_DIR = "../../../../../../scratch/agupt344/siim-acr-pneumothorax"
IMAGE_SIZE = (400, 400)

# Load dataloaders
train_loader, val_loader, test_loader = create_swin_dataloaders(
    data_dir=DATA_DIR,
    batch_size=4,
    image_size=IMAGE_SIZE,
    num_workers=0,
    max_samples=20,
    include_test=True
)

found = False

for images, masks in train_loader:
    # Iterate through batch
    for idx in range(masks.shape[0]):
        mask = masks[idx]  # shape: [1, H, W] or [H, W]

        # Count non-zero pixels
        non_zero = torch.nonzero(mask)

        if non_zero.numel() > 0:
            print(f"✅ Found non-empty mask at batch index {idx}")
            print(f"Mask shape: {mask.shape}")
            print(f"Number of non-zero (mask=1) pixels: {non_zero.shape[0]}")

            # Print first few non-zero values with coordinates
            print("Sample non-zero coordinates and values (up to 10):")
            for coord in non_zero[:10]:
                if mask.ndim == 3:   # (C, H, W)
                    c, y, x = coord
                    print(f"  → Location (C={c}, y={y}, x={x}) = {mask[c, y, x].item()}")
                else:                # (H, W)
                    y, x = coord
                    print(f"  → Location (y={y}, x={x}) = {mask[y, x].item()}")

            found = True
            break

    if found:
        break

if not found:
    print("⚠️ No non-zero masks found in this sample of data.")
