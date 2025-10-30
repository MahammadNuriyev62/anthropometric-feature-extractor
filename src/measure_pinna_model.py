import torch
import torch.nn as nn

def compute_normals_from_depth(
    depth_1xhxw: torch.Tensor, intrinsics_4: torch.Tensor
) -> torch.Tensor:
    """
    depth_1xhxw: [1,H,W] float tensor (depth crop)
    intrinsics_4: [4] float tensor (fx, fy, cx, cy) for the *crop*
    returns: [3,H,W] unit normals (Nx, Ny, Nz)
    """
    assert depth_1xhxw.dim() == 3 and depth_1xhxw.size(0) == 1
    z = depth_1xhxw[0]  # [H,W]
    H, W = z.shape
    fx, fy, cx, cy = intrinsics_4.tolist()
    device = z.device
    dtype = z.dtype

    # pixel grids (u,v)
    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing="xy")  # [W,H]
    uu = uu.t()  # [H,W]
    vv = vv.t()

    # back-project to 3D
    X = (uu - cx) / fx * z
    Y = (vv - cy) / fy * z
    Z = z

    # central differences with edge replication (manual, no F.pad)
    def central_diff_x(t: torch.Tensor) -> torch.Tensor:
        # t: [H,W]
        dx = torch.empty_like(t)
        dx[:, 1:-1] = 0.5 * (t[:, 2:] - t[:, :-2])
        dx[:, 0] = t[:, 1] - t[:, 0]
        dx[:, -1] = t[:, -1] - t[:, -2]
        return dx

    def central_diff_y(t: torch.Tensor) -> torch.Tensor:
        dy = torch.empty_like(t)
        dy[1:-1, :] = 0.5 * (t[2:, :] - t[:-2, :])
        dy[0, :] = t[1, :] - t[0, :]
        dy[-1, :] = t[-1, :] - t[-2, :]
        return dy

    dXdx = central_diff_x(X)
    dYdx = central_diff_x(Y)
    dZdx = central_diff_x(Z)
    dXdy = central_diff_y(X)
    dYdy = central_diff_y(Y)
    dZdy = central_diff_y(Z)

    # normals = (dP/dx) x (dP/dy)
    Nx = dYdx * dZdy - dZdx * dYdy
    Ny = dZdx * dXdy - dXdx * dZdy
    Nz = dXdx * dYdy - dYdx * dXdy

    n = torch.stack([Nx, Ny, Nz], dim=0)  # [3,H,W]

    # normalize; guard zeros & non-finite
    norm = torch.linalg.vector_norm(n, dim=0, keepdim=True).clamp_min(1e-8)
    n = n / norm
    n = torch.where(torch.isfinite(n), n, torch.zeros_like(n))
    return n

class DepthwiseSeparableConv(nn.Module):
    """Efficient depthwise separable convolution"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation using camera intrinsics"""
    def __init__(self, num_channels, intrinsics_dim=4):
        super().__init__()
        self.gamma_fc = nn.Linear(intrinsics_dim, num_channels)
        self.beta_fc = nn.Linear(intrinsics_dim, num_channels)

    def forward(self, x, intrinsics):
        # x: (B, C, H, W)
        # intrinsics: (B, 4)
        gamma = self.gamma_fc(intrinsics).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_fc(intrinsics).unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return gamma * x + beta

class DepthBlock(nn.Module):
    """Efficient residual block with FiLM conditioning"""
    def __init__(self, channels, intrinsics_dim=4, stride=1):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels, stride=stride)
        self.film1 = FiLMLayer(channels, intrinsics_dim)
        self.conv2 = DepthwiseSeparableConv(channels, channels)
        self.film2 = FiLMLayer(channels, intrinsics_dim)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels)
            )

    def forward(self, x, intrinsics):
        identity = x

        out = self.conv1(x)
        out = self.film1(out, intrinsics)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.film2(out, intrinsics)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

class DepthPinnaNet(nn.Module):
    def __init__(self, input_channels=4, num_outputs=5):
        super().__init__()
        
        self.input_channels = input_channels

        # Stem: 1 -> 32 channels
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=7, stride=2, padding=3, bias=False),  # S5: 4 channels (D+N)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # After stem: 128x64 -> 64x32

        # Efficient depth feature extraction with FiLM conditioning
        self.block1 = DepthBlock(32, stride=1)   # 64x32
        self.block2 = DepthBlock(32, stride=2)   # 32x16
        self.block3 = DepthBlock(32, stride=1)   # 32x16
        self.block4 = DepthBlock(32, stride=2)   # 16x8
        self.block5 = DepthBlock(32, stride=1)   # 16x8

        # Squeeze-and-Excitation for channel attention
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(32, 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 32, 1),
            nn.Sigmoid()
        )

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Intrinsics processing branch
        self.intrinsics_fc = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        # Fusion and prediction head
        self.head = nn.Sequential(
            nn.Linear(32 + 16, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, num_outputs)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, depth_image, camera_intrinsics):
        # Normalize intrinsics to reasonable range (helps with training stability)
        intrinsics_norm = camera_intrinsics / torch.tensor([1000.0, 1000.0, 100.0, 100.0],
                                                            device=depth_image.device)
        
        if self.input_channels == 4:        
            B = depth_image.shape[0]
            
            normals = []
            for b in range(B):
                norm = compute_normals_from_depth(
                    depth_image[b], camera_intrinsics[b]
                )  # [3,H,W]
                normals.append(norm)
            normals = torch.stack(normals, dim=0)  # [B,3,H,W]
            depth_image = torch.cat([depth_image, normals], dim=1)  # [B,4,H,W]
            assert depth_image.shape[1] == 4

        # Depth feature extraction with FiLM conditioning
        x = self.stem(depth_image)
        x = self.block1(x, intrinsics_norm)
        x = self.block2(x, intrinsics_norm)
        x = self.block3(x, intrinsics_norm)
        x = self.block4(x, intrinsics_norm)
        x = self.block5(x, intrinsics_norm)

        # Channel attention
        se_weight = self.se(x)
        x = x * se_weight

        # Global pooling
        depth_features = self.global_pool(x).flatten(1)  # (B, 32)

        # Process intrinsics separately
        intrinsics_features = self.intrinsics_fc(intrinsics_norm)  # (B, 16)

        # Concatenate and predict
        combined = torch.cat([depth_features, intrinsics_features], dim=1)  # (B, 48)
        output = self.head(combined)

        return output