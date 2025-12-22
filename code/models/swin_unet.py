import numpy as np
import os
import cv2
from datetime import datetime

from pandas import test
from utils import *
from train import train
from dataset import OptimizedImageDataset
from PIL import Image
import torch
import torch.nn as nn
from code.models.pneumothorax_dataset import create_swin_dataloaders, SimplePneumothoraxDataset
from transformers import get_cosine_schedule_with_warmup

from .losses.dice_loss import BinaryDiceLoss
from .losses.mixed_loss import MixedLoss
from .losses.focal_loss import FocalLoss
from .losses.twersky_focal_loss import FocalTverskyLoss
from .losses.mixed_f1_loss import MixedF1Loss
from .losses.mixed_patch_f1_loss import MixedPatchF1Loss
from torch.utils.data import DataLoader

from .encoders.swin import swin_pretrained_s, swin_pretrained_b
from .decoders.custom_decoder import Decoder
import sys

sys.path.append("..")


# Sizes for 1024x1024 input images
# Swin-S: 96->192->384->768 channels, spatial dims: 256->128->64->32
INFERED_SIZES = [(768, 384), (384, 192), (192, 96), (96, 48)]
# Swin-B: 128->256->512->1024 channels, spatial dims: 256->128->64->32  
INFERED_SIZES_B = [(1024, 512), (512, 256), (256, 128), (128, 64)]

class SwinUNet(nn.Module):
    def __init__(self, model_type: str = "small"):
        assert model_type in {"small", "base"}
        super(SwinUNet, self).__init__()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if model_type == "small":
            self.encoder = swin_pretrained_s().to(device)
            self.decoder = Decoder(INFERED_SIZES).to(device)
            self.prev_conv = nn.Conv2d(
                INFERED_SIZES[0][0],
                INFERED_SIZES[0][0],
                kernel_size=3,
                padding=1,
                bias=True,
            )
            self.tail = nn.Sequential(
                nn.Conv2d(3, INFERED_SIZES[-1][-1], 3, padding=1),  # Keep 1024x1024
                nn.ReLU(),
                nn.BatchNorm2d(INFERED_SIZES[-1][-1]),
                nn.Conv2d(
                    INFERED_SIZES[-1][-1],
                    INFERED_SIZES[-1][-1],
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(),
            )
        else:
            self.encoder = swin_pretrained_b().to(device)
            self.decoder = Decoder(sizes=INFERED_SIZES_B).to(device)

            self.tail = nn.Sequential(
                nn.Conv2d(3, INFERED_SIZES_B[-1][-1], 3, padding=1),  # Keep 1024x1024
                nn.BatchNorm2d(INFERED_SIZES_B[-1][-1]),
                nn.ReLU(),
                nn.Conv2d(
                    INFERED_SIZES_B[-1][-1],
                    INFERED_SIZES_B[-1][-1],
                    kernel_size=3,
                    padding=1,
                ),
                nn.ReLU(),
            )
        self.last_n_channels = self.decoder.last_convs[-2].out_channels
        self.head = nn.Sequential(
            nn.Conv2d(self.last_n_channels, self.last_n_channels // 2, 1),
            nn.ReLU(),
            nn.BatchNorm2d(self.last_n_channels // 2),
            nn.Conv2d(self.last_n_channels // 2, 3, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x_tail = self.tail(x)
        x = self.encoder(x)
        self.encoder.x_skips.reverse()
        x = self.decoder(x, self.encoder.x_skips + [x_tail])

        return self.head(x)

def get_param_groups(model):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias") or "norm" in name.lower() or "pos_embed" in name:
            no_decay.append(param)  # LayerNorm, biases, pos embeddings → no weight decay
        else:
            decay.append(param)

    return decay, no_decay

def run(
    data_path: str,
    n_epochs: int = 20,
    batch_size: int = 16,
    model_save_dir: str = None,
    checkpoint_path: str = None,
    model_type: str = "base",
    loss: str = "dice",
    num_workers: int = 16,
):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    assert loss in {"bce", "dice", "mixed", "focal", "twersky", "f1", "patch-f1"}
    log(f"Training Swin-{model_type.capitalize()}-UNet...")
    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )  # automatically select device
    
    IMAGE_SIZE = (512,512)  # Updated to 1024x1024 images
    MAX_SAMPLES = 0  # Use smaller sample to test all three loaders quickly

    train_loader, val_loader, test_loader = create_swin_dataloaders(
            data_dir=data_path,
            batch_size=batch_size,
            train_split_ratio=0.9,
            image_size=IMAGE_SIZE,
            num_workers=num_workers,  # Single threaded for debugging
            max_samples=MAX_SAMPLES,
            include_test=True
        )
    model = SwinUNet(model_type=model_type).to(device)

    # model.encoder.features.requires_grad_ = False
    # param.requires_grad = False
    # model.encoder.weight.requires_grad = False
    # exit()
    metric_fns = {
    "acc": accuracy_fn, 
    "dice": dice_coefficient_percentage_fn,
    "iou": iou_fn,
    "sensitivity": sensitivity_fn,
    "specificity": specificity_fn
}
    best_metric_fns = {"dice": dice_coefficient_percentage_fn}
    # Observe that all parameters are being optimized
    # Start with higher learning rate for better initial convergence
    encoder = model.encoder
    decoder = nn.ModuleList([model.decoder, model.head, model.tail])

    enc_decay, enc_no_decay = get_param_groups(encoder)
    dec_decay, dec_no_decay = get_param_groups(decoder)
    
    optimizer_ft = torch.optim.AdamW([
        {"params": enc_decay, "lr": 1e-4, "weight_decay": 0.05},
        {"params": enc_no_decay, "lr": 1e-4, "weight_decay": 0.0},
        {"params": dec_decay, "lr": 1e-3, "weight_decay": 1e-4},  # Reduced from 3e-4 to 1e-4
        {"params": dec_no_decay, "lr": 1e-3, "weight_decay": 0.0},  # Reduced from 3e-4 to 1e-4
    ],betas=(0.9, 0.999), eps=1e-8)
    
    #optimizer_ft = torch.optim.Adam(model.parameters())
    # Add learning rate scheduler for better convergence
    total_steps = len(train_loader) * n_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer_ft,
        num_warmup_steps=0.03 * total_steps,
        num_training_steps=total_steps
    )

    # Decay LR by a factor of 0.1 every 7 epochs
    # exp_lr_scheduler = torch.optim.lr_scheduler.StepLR(
    #     optimizer_ft, step_size=7, gamma=0.1
    # )

    if loss == "bce":
        loss_fn = torch.nn.BCELoss()
    elif loss == "dice":
        loss_fn = BinaryDiceLoss()
    elif loss == "mixed":
        loss_fn = MixedLoss()
    elif loss == "focal":
        loss_fn = FocalLoss()
    elif loss == "twersky":
        loss_fn = FocalTverskyLoss()
    elif loss == "f1":
        loss_fn = MixedF1Loss(
            # Can be changed
            other_loss=FocalLoss(),
        )
    elif loss == "patch-f1":
        loss_fn = MixedPatchF1Loss(
            # Can be changed
            other_loss=FocalLoss(),
        )
    else:
        raise NotImplementedError(f"Loss {loss} is not implemented")

    metric_fns = {
    "acc": accuracy_fn, 
    "dice": dice_coefficient_percentage_fn,
    "iou": iou_fn,
    "sensitivity": sensitivity_fn,
    "specificity": specificity_fn
}
    best_metric_fns = {"dice": dice_coefficient_percentage_fn}

    best_weights_path = train(
        train_dataloader=train_loader,
        eval_dataloader=val_loader,
        test_dataloader=test_loader,
        model=model,
        loss_fn=loss_fn,
        metric_fns=metric_fns,
        best_metric_fn=best_metric_fns,
        optimizer=optimizer_ft,
        scheduler=scheduler,
        n_epochs=n_epochs,
        checkpoint_path=checkpoint_path,
        save_state=True,
        model_save_path=model_save_dir,
        model_name="swin-unet",
    )

    log("Training done!")
    

