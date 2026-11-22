"""SRCNN and residual convolutional networks for 2x image super-resolution."""
from torch import nn
from torch.nn import functional as F


def bicubic(x):
    # This common baseline is also the SRCNN input and residual global skip.
    return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)


class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4), nn.ReLU(),
            nn.Conv2d(64, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 3, 5, padding=2),
        )

    def forward(self, x):
        return self.net(bicubic(x))


class ResidualBlock(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + 0.1 * self.net(x)


class ResidualSR(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.head = nn.Conv2d(3, 32, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock() for _ in range(blocks)))
        self.up = nn.Sequential(nn.Conv2d(32, 128, 3, padding=1), nn.PixelShuffle(2),
                                nn.Conv2d(32, 3, 3, padding=1))
        # Learn a correction to bicubic; zero initialization starts at the baseline.
        nn.init.zeros_(self.up[-1].weight)
        nn.init.zeros_(self.up[-1].bias)

    def forward(self, x):
        return bicubic(x) + self.up(self.body(self.head(x)))


def build_model(name):
    if name == "srcnn":
        return SRCNN()
    if name in ("residual2", "residual4"):
        return ResidualSR(int(name[-1]))
    raise ValueError(name)
