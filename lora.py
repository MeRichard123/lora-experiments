import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import AutoModelForCausalLM

class LoRALinear(nn.Module):
    def __init__(self, base_linear, r=4, alpha=1.0):
        super().__init__()

        in_features = base_linear.in_features
        out_features = base_linear.out_features

        # frozen base weights 
        self.weight = nn.Parameter(
            base_linear.weight.data.clone(),
            requires_grad = False
        )

        if base_linear.bias is not None:
            self.bias = nn.Parameter(
                base_linear.bias.data.clone(),
                requires_grad = False
            )
        else:
            self.bias = None

        # Lora Params 
        self.A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_features, r))

        self.scaling = alpha / r

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        lora = F.linear(x, self.B @ self.A) * self.scaling
        return base + lora

class QLoRALinear(nn.Module):
    def __init__(self, base_linear, r=4, alpha=1.0):
        super().__init__()
        # quantise the base weights
        qweight, scale = self.quantise_weight(base_linear.weight.data)

        self.qweight = nn.Parameter(qweight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)

        in_features = base_linear.in_features
        out_features = base_linear.out_features

        # frozen base weights 
        self.weight = nn.Parameter(
            base_linear.weight.data.clone(),
            requires_grad = False
        )

        if base_linear.bias is not None:
            self.bias = nn.Parameter(
                base_linear.bias.data.clone(),
                requires_grad = False
            )
        else:
            self.bias = None

        # Lora Params 
        self.A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_features, r))

        self.scaling = alpha / r

    def quantise_weight(self, w):
        scale = w.abs().max(dim=1, keepdim=True).values / 127 
        q = torch.round(w / scale).clamp(-128, 127).to(torch.int8)
        return q, scale

    def forward(self, x):
        # dequantise 
        weight = self.qweight.float() * self.scale

        base = F.linear(x, weight, self.bias)
        lora = F.linear(x, self.B @ self.A) * self.scaling
        return base + lora

class LinearWithDoRAMerged(nn.Module):
    def __init__(self, linear: nn.Linear, lora_layer, alpha: float):
        """
        Args:
            linear: the original nn.Linear layer (frozen)
            lora_layer: your existing LoRALayer instance (with A, B, alpha)
            alpha: LoRA scaling factor
        """
        super().__init__()
        self.linear = linear                  # frozen base weight
        self.lora = lora_layer                # already has A, B
        self.alpha = alpha

        # Directional scaling parameter
        # Shape: [1, out_features] (scales each output dimension)
        self.m = nn.Parameter(self.linear.weight.norm(p=2, dim=0, keepdim=True))

    def forward(self, x):
        # Compute LoRA weight: shape [out_features, in_features]
        lora_weight = self.lora.B @ self.lora.A  # note: B @ A is [out, in]
        # Combine base weight + LoRA
        numerator = self.linear.weight + self.alpha * lora_weight
        # Compute directional component (normalize each output column)
        directional_component = numerator / numerator.norm(p=2, dim=0, keepdim=True)
        # Rescale by learnable m
        new_weight = self.m * directional_component
        # Linear forward
        return F.linear(x, new_weight, self.linear.bias)



