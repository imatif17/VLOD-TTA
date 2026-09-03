# yoloworld/adapters/conv_adapter.py
import torch.nn as nn
from torch.nn import init
import torch
class ConvAdapter(nn.Module):
    """A light-weight, plug-and-play adapter for CNN backbones."""
    def __init__(self, in_channels, reduction=2, kernel_size=3):
        super().__init__()
        mid = in_channels // reduction
        padding = kernel_size // 2
        self.adapter = nn.Sequential(
            # 1×1 down-projection
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            # depth-wise 3×3
            nn.Conv2d(mid, mid, kernel_size=kernel_size,
                      padding=padding, groups=mid, bias=False),
            nn.ReLU(inplace=True),
            # 1×1 up-projection
            nn.Conv2d(mid, in_channels, kernel_size=1, bias=False),
        )
        last_conv = self.adapter[-1]
        init.zeros_(last_conv.weight)
        # Optionally init the rest as usual:
        for m in self.adapter[:-1]:
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        return x + self.adapter(x)

