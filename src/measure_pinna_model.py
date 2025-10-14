import torch
from src.depthnet import DepthNet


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
        super().__init__(input_channels=4, num_outputs=5)

    def forward(self, depth_image, camera_intrinsics):
        """
        Args:
            depth_image: (B, 4, H, W) - depth image
            camera_intrinsics: (B, 4) - fx, fy, cx, cy
        Returns:
            (B, num_outputs) - predicted measurements
        """

        # transform depth to curvatures and normals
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
