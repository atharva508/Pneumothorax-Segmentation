import torch.nn as nn
from .dice_loss import BinaryDiceLoss
import torch
import torch.nn.functional as F
import torch.nn as nn

# PyTorch
ALPHA = 0.8
GAMMA = 2

class MixedLoss(nn.Module):
    def __init__(
        self,
        weights=[0.5, 0.5],
        alpha = ALPHA,
        gamma = GAMMA,
        smooth: float = 1.0,
        reduction: str = "none",
        p: int = 2,
    ):
        super(MixedLoss, self).__init__()
        self.weights = weights
        self.alpha = alpha
        self.gamma = gamma
        self.dice_loss = BinaryDiceLoss(
            smooth=smooth,
            p=p,
            reduction=reduction,
        )

        self.bce_loss = nn.modules.BCELoss()

    def forward(self, y_hat, y):
        bce_loss = self.bce_loss(y_hat, y)
        bce_exp = torch.exp(-bce_loss)       
        focal_loss = self.alpha*((1-bce_exp)**self.gamma)*bce_loss

        dice_loss = self.dice_loss(y_hat, y)

        return self.weights[0] * focal_loss + self.weights[1] * dice_loss
