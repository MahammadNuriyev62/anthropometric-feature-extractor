from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
from transformers import Dinov2Model
from transformers.modeling_outputs import SequenceClassifierOutput


class RGBDPatchProjection(nn.Module):
    def __init__(self, rgb_projection: nn.Conv2d) -> None:
        super().__init__()
        self.rgb_projection = rgb_projection
        self.depth_projection = nn.Conv2d(
            1,
            rgb_projection.out_channels,
            kernel_size=rgb_projection.kernel_size,
            stride=rgb_projection.stride,
            padding=rgb_projection.padding,
            bias=False,
        )
        nn.init.zeros_(self.depth_projection.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.rgb_projection.weight

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.rgb_projection(pixel_values[:, :3]) + self.depth_projection(
            pixel_values[:, 3:]
        )


class RGBDDinov2Encoder(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if pretrained:
            self.backbone = Dinov2Model.from_pretrained(model_name)
        else:
            self.backbone = Dinov2Model(Dinov2Model.from_pretrained(model_name).config)
        old_projection = self.backbone.embeddings.patch_embeddings.projection
        self.backbone.embeddings.patch_embeddings.projection = RGBDPatchProjection(
            old_projection
        )
        self.backbone.embeddings.patch_embeddings.num_channels = 4
        self.backbone.config.num_channels = 4
        self.hidden_size = self.backbone.config.hidden_size

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=pixel_values).last_hidden_state

    def set_trainable_last_blocks(self, num_blocks: int) -> None:
        for parameter in self.parameters():
            parameter.requires_grad = False
        depth_projection = (
            self.backbone.embeddings.patch_embeddings.projection.depth_projection
        )
        for parameter in depth_projection.parameters():
            parameter.requires_grad = True
        for block in self.backbone.encoder.layer[-num_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in self.backbone.layernorm.parameters():
            parameter.requires_grad = True


class ProjectionHead(nn.Module):
    def __init__(self, input_size: int, output_size: int = 256) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, input_size * 2),
            nn.GELU(),
            nn.Linear(input_size * 2, output_size),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.layers(values), dim=-1)


class RGBDDinoStudentTeacher(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        train_last_blocks: int = 4,
        mask_ratio: float = 0.3,
    ) -> None:
        super().__init__()
        self.student = RGBDDinov2Encoder(model_name)
        self.student.set_trainable_last_blocks(train_last_blocks)
        self.teacher = copy.deepcopy(self.student)
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False
        self.student_projector = ProjectionHead(self.student.hidden_size)
        self.teacher_projector = copy.deepcopy(self.student_projector)
        for parameter in self.teacher_projector.parameters():
            parameter.requires_grad = False
        self.predictor = ProjectionHead(256, 256)
        self.mask_ratio = mask_ratio
        self.patch_size = self.student.backbone.config.patch_size

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        self.teacher_projector.eval()
        return self

    def _mask_patches(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patch_rows = images.shape[-2] // self.patch_size
        patch_cols = images.shape[-1] // self.patch_size
        mask = torch.rand(
            images.shape[0], patch_rows, patch_cols, device=images.device
        ) < self.mask_ratio
        pixel_mask = mask.repeat_interleave(self.patch_size, 1).repeat_interleave(
            self.patch_size, 2
        )
        return images.masked_fill(pixel_mask.unsqueeze(1), 0.0), mask.flatten(1)

    @staticmethod
    def _cosine_loss(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return 2.0 - 2.0 * (first * second.detach()).sum(dim=-1)

    def _global_direction(
        self, student_view: torch.Tensor, teacher_view: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        student_token = self.predictor(
            self.student_projector(self.student(student_view)[:, 0])
        )
        with torch.no_grad():
            teacher_token = self.teacher_projector(self.teacher(teacher_view)[:, 0])
        loss = self._cosine_loss(student_token, teacher_token).mean()
        per_dimension_std = student_token.std(dim=0)
        feature_std = per_dimension_std.mean()
        variance_loss = nn.functional.relu(0.05 - per_dimension_std).mean()
        return loss, feature_std, variance_loss

    def _patch_direction(
        self, student_view: torch.Tensor, teacher_view: torch.Tensor
    ) -> torch.Tensor:
        masked_view, patch_mask = self._mask_patches(student_view)
        student_tokens = self.student(masked_view)
        with torch.no_grad():
            teacher_tokens = self.teacher(teacher_view)
        student_patches = self.predictor(
            self.student_projector(student_tokens[:, 1:])
        )
        teacher_patches = self.teacher_projector(teacher_tokens[:, 1:])
        patch_losses = self._cosine_loss(student_patches, teacher_patches)
        return (patch_losses * patch_mask).sum() / patch_mask.sum().clamp_min(1)

    def forward(
        self,
        global_one: torch.Tensor,
        global_two: torch.Tensor,
        patch_one: torch.Tensor,
        patch_two: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        global_loss_one, std_one, variance_one = self._global_direction(
            global_one, global_two
        )
        global_loss_two, std_two, variance_two = self._global_direction(
            global_two, global_one
        )
        global_loss = (global_loss_one + global_loss_two) / 2
        patch_loss = self._patch_direction(patch_one, patch_two)
        variance_loss = (variance_one + variance_two) / 2
        return {
            "loss": global_loss + patch_loss + 10.0 * variance_loss,
            "global_loss": global_loss.detach(),
            "patch_loss": patch_loss.detach(),
            "variance_loss": variance_loss.detach(),
            "feature_std": ((std_one + std_two) / 2).detach(),
        }

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        for student, teacher in zip(
            self.student.parameters(), self.teacher.parameters(), strict=True
        ):
            teacher.lerp_(student, 1.0 - momentum)
        for student, teacher in zip(
            self.student_projector.parameters(),
            self.teacher_projector.parameters(),
            strict=True,
        ):
            teacher.lerp_(student, 1.0 - momentum)

    def save_encoder(self, path: str | Path) -> None:
        torch.save(self.teacher.state_dict(), path)


class RGBDThreeViewRegressor(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        encoder_checkpoint: str | Path | None = None,
        num_outputs: int = 11,
    ) -> None:
        super().__init__()
        self.encoder = RGBDDinov2Encoder(model_name)
        if encoder_checkpoint is not None:
            state = torch.load(encoder_checkpoint, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state)
        hidden = self.encoder.hidden_size
        attention = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=6,
            dim_feedforward=hidden * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.regression_head = nn.ModuleDict(
            {
                "regression_token": nn.Embedding(1, hidden),
                "view_embeddings": nn.Embedding(3, hidden),
                "depth_projection": nn.Sequential(
                    nn.Linear(4, hidden), nn.LayerNorm(hidden)
                ),
                "fusion": nn.TransformerEncoder(attention, num_layers=1),
                "head": self._readout(hidden * 2, 1),
                "ear": self._readout(hidden * 2, 5),
            }
        )
        nn.init.trunc_normal_(
            self.regression_head["regression_token"].weight, std=0.02
        )
        self.num_outputs = num_outputs

    @staticmethod
    def _readout(input_size: int, output_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, 192),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(192, output_size),
        )

    def set_trainable(self, policy: str, last_blocks: int = 2) -> dict[str, int]:
        if policy not in {"head_only", "last_blocks", "full"}:
            raise ValueError(f"Unknown policy: {policy}")
        for parameter in self.parameters():
            parameter.requires_grad = policy == "full"
        for parameter in self.regression_head.parameters():
            parameter.requires_grad = True
        if policy == "last_blocks":
            self.encoder.set_trainable_last_blocks(last_blocks)
        elif policy == "head_only":
            depth_projection = (
                self.encoder.backbone.embeddings.patch_embeddings.projection.depth_projection
            )
            for parameter in depth_projection.parameters():
                parameter.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "total": total}

    def forward(
        self,
        pixel_values: torch.Tensor,
        depth_stats: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> SequenceClassifierOutput:
        batch_size, num_views, channels, height, width = pixel_values.shape
        tokens = self.encoder(
            pixel_values.reshape(batch_size * num_views, channels, height, width)
        )
        view_tokens = tokens[:, 0].reshape(batch_size, num_views, -1)
        roles = self.regression_head["view_embeddings"](
            torch.arange(num_views, device=pixel_values.device)
        )
        view_tokens = (
            view_tokens
            + roles.unsqueeze(0)
            + self.regression_head["depth_projection"](depth_stats.float())
        )
        regression_token = (
            self.regression_head["regression_token"].weight.unsqueeze(0).expand(
                batch_size, -1, -1
            )
        )
        fused_tokens = self.regression_head["fusion"](
            torch.cat((regression_token, view_tokens), dim=1)
        )
        fused = fused_tokens[:, 0]
        left, front, right = fused_tokens[:, 1:].unbind(dim=1)
        head_width = self.regression_head["head"](torch.cat((fused, front), dim=-1))
        left_ear = self.regression_head["ear"](torch.cat((fused, left), dim=-1))
        right_ear = self.regression_head["ear"](torch.cat((fused, right), dim=-1))
        logits = torch.cat((head_width, left_ear, right_ear), dim=-1)
        loss = None if labels is None else nn.functional.mse_loss(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)
