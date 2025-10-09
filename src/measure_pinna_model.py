import torch
from src.depthnet import DepthNet
import torch.nn.functional as F


def compute_curvatures_from_depth(
    depth_1xhxw: torch.Tensor, intrinsics_4: torch.Tensor
) -> torch.Tensor:
    """
    Computes mean and Gaussian curvature from depth.
    Returns [2, H, W] tensor (mean_curv, gauss_curv).
    """
    assert depth_1xhxw.dim() == 3 and depth_1xhxw.size(0) == 1
    z = depth_1xhxw[0]  # [H, W]
    fx, fy, cx, cy = intrinsics_4.tolist()
    device = z.device
    dtype = z.dtype
    H, W = z.shape

    # Manual Gaussian blur using conv2d
    kernel_size = 3
    sigma = 1.0
    pad = kernel_size // 2

    # Create 1D Gaussian kernel
    k = torch.arange(-pad, pad + 1, device=device, dtype=dtype)
    g = torch.exp(-0.5 * (k / sigma) ** 2)
    g = g / g.sum()

    # 2D kernel [1, 1, ks, ks]
    kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)

    # Pad with reflect mode
    z_padded = F.pad(z.unsqueeze(0).unsqueeze(0), (pad, pad, pad, pad), mode="reflect")

    # Apply blur
    z_smooth = F.conv2d(z_padded, kernel_2d).squeeze(0).squeeze(0)  # [H, W]

    # Pixel grids (u,v)
    u = torch.arange(W, device=device, dtype=dtype)
    v = torch.arange(H, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing="xy")  # [W, H]
    uu = uu.t()  # [H, W]
    vv = vv.t()

    # Back-project to 3D
    X = (uu - cx) / fx * z_smooth
    Y = (vv - cy) / fy * z_smooth
    Z = z_smooth

    # Central differences with edge replication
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

    # First partials (scaled to metric space)
    dXdx = central_diff_x(X)
    dYdy = central_diff_y(Y)
    Zu = central_diff_x(Z) / dXdx.clamp_min(1e-8)
    Zv = central_diff_y(Z) / dYdy.clamp_min(1e-8)

    # Second partials
    Zuu = central_diff_x(Zu)
    Zvv = central_diff_y(Zv)
    Zuv = 0.5 * (central_diff_y(Zu) + central_diff_x(Zv))  # Symmetric cross derivative

    # Denominator for curvatures
    denom = 1 + Zu**2 + Zv**2
    denom_sq = denom**2
    denom_sqrt3 = denom**1.5

    # Gaussian curvature K = (Zuu * Zvv - Zuv^2) / (1 + Zu^2 + Zv^2)^2
    gauss_curv = (Zuu * Zvv - Zuv**2) / denom_sq.clamp_min(1e-6)

    # Mean curvature H = [(1 + Zv^2) Zuu + (1 + Zu^2) Zvv - 2 Zu Zv Zuv] / [2 (1 + Zu^2 + Zv^2)^{3/2}]
    num_mean = (1 + Zv**2) * Zuu + (1 + Zu**2) * Zvv - 2 * Zu * Zv * Zuv
    mean_curv = num_mean / (2 * denom_sqrt3.clamp_min(1e-6))

    curv = torch.stack([mean_curv, gauss_curv], dim=0)

    # Normalize: clip outliers and tanh for [-1,1] range
    curv = torch.clamp(curv, min=-10, max=10)  # Arbitrary clip; adjust based on data
    curv = torch.tanh(curv)
    curv = torch.nan_to_num(curv, nan=0.0, posinf=0.0, neginf=0.0)

    return curv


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


class DepthPinnaNet(DepthNet):
    def __init__(self):
        super().__init__(input_channels=6, num_outputs=5)

    def forward(self, depth_image, camera_intrinsics):
        """
        Args:
            depth_image: (B, 6, H, W) - depth image
            camera_intrinsics: (B, 4) - fx, fy, cx, cy
        Returns:
            (B, num_outputs) - predicted measurements
        """

        # transform depth to curvatures and normals
        B = depth_image.shape[0]

        curvatures = []
        normals = []
        for b in range(B):
            curv = compute_curvatures_from_depth(
                depth_image[b], camera_intrinsics[b]
            )  # [2,H,W]
            norm = compute_normals_from_depth(
                depth_image[b], camera_intrinsics[b]
            )  # [3,H,W]
            curvatures.append(curv)
            normals.append(norm)
        curvatures = torch.stack(curvatures, dim=0)  # [B,2,H,W]
        normals = torch.stack(normals, dim=0)  # [B,3,H,W]
        depth_image = torch.cat([depth_image, normals, curvatures], dim=1)  # [B,6,H,W]
        assert depth_image.shape[1] == 6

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
