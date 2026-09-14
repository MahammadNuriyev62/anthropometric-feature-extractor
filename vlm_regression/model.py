from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForImageTextToText
from transformers.modeling_outputs import SequenceClassifierOutput


class SmolVLMRegressor(nn.Module):
    """SmolVLM with its language-model head replaced by an 11-value regressor."""

    def __init__(
        self,
        model_name: str,
        num_outputs: int = 11,
        dropout: float = 0.1,
        dtype: torch.dtype = torch.float32,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if pretrained:
            generative_model = AutoModelForImageTextToText.from_pretrained(
                model_name, dtype=dtype
            )
        else:
            config = AutoConfig.from_pretrained(model_name)
            generative_model = AutoModelForImageTextToText.from_config(config)
            generative_model.to(dtype=dtype)
        self.backbone = generative_model.model
        hidden_size = generative_model.config.text_config.hidden_size
        del generative_model
        self.regression_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_outputs),
        )
        self.num_outputs = num_outputs

    def set_trainable(
        self, policy: str, vision_layers: int = 2, language_layers: int = 2
    ) -> dict[str, int]:
        valid_policies = {
            "head_only",
            "connector",
            "vision_last",
            "language_last",
            "full",
        }
        if policy not in valid_policies:
            raise ValueError(f"Unknown policy {policy!r}; choose from {sorted(valid_policies)}")

        for parameter in self.parameters():
            parameter.requires_grad = policy == "full"
        for parameter in self.regression_head.parameters():
            parameter.requires_grad = True

        if policy in {"connector", "vision_last", "language_last"}:
            for parameter in self.backbone.connector.parameters():
                parameter.requires_grad = True
        if policy == "vision_last":
            layers = self.backbone.vision_model.encoder.layers
            for layer in layers[-vision_layers:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
            for parameter in self.backbone.vision_model.post_layernorm.parameters():
                parameter.requires_grad = True
        if policy == "language_last":
            layers = self.backbone.text_model.layers
            for layer in layers[-language_layers:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True
            for parameter in self.backbone.text_model.norm.parameters():
                parameter.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"trainable": trainable, "total": total}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SequenceClassifierOutput:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            use_cache=False,
            return_dict=True,
        )
        token_positions = torch.arange(
            attention_mask.shape[1], device=attention_mask.device
        ).expand_as(attention_mask)
        last_token_indices = (token_positions * attention_mask).argmax(dim=1)
        pooled = outputs.last_hidden_state[
            torch.arange(input_ids.shape[0], device=input_ids.device),
            last_token_indices,
        ]
        logits = self.regression_head(pooled.float())
        loss = None if labels is None else nn.functional.mse_loss(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)
