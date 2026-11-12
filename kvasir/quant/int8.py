from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight = weight.float()
    max_abs = weight.abs().amax(dim=1)
    scale = (max_abs / 127.0).clamp(min=torch.finfo(torch.float32).tiny)
    quantized = torch.round(weight / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return quantized, scale


def dequantize_per_channel(quantized: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return quantized.float() * scale.unsqueeze(1)


class QuantLinear(nn.Module):
    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "QuantLinear":
        qweight, scale = quantize_per_channel(linear.weight.detach())
        bias = None if linear.bias is None else linear.bias.detach().clone()
        return cls(qweight, scale, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.qweight.to(x.dtype)) * self.scale.to(x.dtype)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out


def quantize_model(model: nn.Module, include_lm_head: bool = False) -> int:
    replaced = 0
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            if parent_name == "" and child_name == "lm_head" and not include_lm_head:
                continue
            setattr(parent, child_name, QuantLinear.from_linear(child))
            replaced += 1
    return replaced


def quantized_copy(model: nn.Module, include_lm_head: bool = False) -> nn.Module:
    clone = copy.deepcopy(model)
    quantize_model(clone, include_lm_head)
    return clone.eval()


def model_size_bytes(model: nn.Module) -> int:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)
