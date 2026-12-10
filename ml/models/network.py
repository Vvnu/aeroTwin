import torch
from torch import nn


class TemperatureNet(nn.Module):
    """Maps (x, y, z, t) to temperature.

    Tanh is used because it is smooth: the physics loss in Week 2
    needs second derivatives, which are zero almost everywhere with ReLU.
    """

    def __init__(self, width: int = 64, depth: int = 4):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(4, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return self.net(xyzt)
