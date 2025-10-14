import torch
from torch import nn


class DepthNet(nn.Module):
    def __init__(self, num_outputs=5, input_channels=1):
        super().__init__()

        # Simple convolutional feature extractor
        # Input: (B, 1, 128, 64)
        self.conv_layers = nn.Sequential(
            # Conv1: 1 -> 32 channels, downsample
            nn.Conv2d(input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(2),  # 128x64 -> 64x32 -> 32x16
            # Conv2: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),  # 32x16 -> 16x8
            # Conv3: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Simple intrinsics processing
        self.intrinsics_fc = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
        )

        # Prediction head (fusing depth features + intrinsics)
        self.head = nn.Sequential(
            nn.Linear(128 + 64, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_outputs),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, depth_image, camera_intrinsics):
        """
        Args:
            depth_image: (B, 1, H, W) - depth image
            camera_intrinsics: (B, 4) - fx, fy, cx, cy
        Returns:
            (B, num_outputs) - predicted measurements
        """
        # Extract depth features
        depth_features = self.conv_layers(depth_image)  # (B, 128, 16, 8)
        depth_features = self.global_pool(depth_features)  # (B, 128, 1, 1)
        depth_features = depth_features.flatten(1)  # (B, 128)

        # Process intrinsics
        intrinsics_features = self.intrinsics_fc(camera_intrinsics)  # (B, 32)

        # Fuse and predict
        combined = torch.cat([depth_features, intrinsics_features], dim=1)  # (B, 160)
        output = self.head(combined)  # (B, num_outputs)

        return output
