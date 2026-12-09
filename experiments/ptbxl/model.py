"""Model: ResNet1D based on benchmark model resnet1d_wang from ecg_ptbxl_benchmarking
(Strodthoff et al. 2021)"""
from __future__ import annotations
import torch
from torch import nn


class ResidualBlock1D(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.relu(out)


class ResNet1D(nn.Module):
   
    def __init__(self, input_channels: int = 12, n_classes: int = 5, inplanes: int = 128):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv1d(input_channels, inplanes, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(inplanes), nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock1D(inplanes, inplanes, stride=1)
        self.layer2 = ResidualBlock1D(inplanes, inplanes, stride=2)
        self.layer3 = ResidualBlock1D(inplanes, inplanes, stride=2)

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        concat_features = inplanes * 2  

        self.head = nn.Sequential(
            nn.BatchNorm1d(concat_features),
            nn.Dropout(0.25),
            nn.Linear(concat_features, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        avg = self.global_avg_pool(x).squeeze(-1)
        mx = self.global_max_pool(x).squeeze(-1)
        x = torch.cat([avg, mx], dim=1)
        return self.head(x)
