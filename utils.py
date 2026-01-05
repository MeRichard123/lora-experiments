from lora import LoRALinear, QLoRALinear, LinearWithDoRAMerged
import torch.nn as nn
import torch

def replace_linear_with_lora(module, r=4, alpha=1.0, lora_type='lora', target_names=None):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            if target_names is None or name in target_names:
                match lora_type:
                    case 'lora':
                        setattr(module, name, LoRALinear(child, r, alpha))
                    case 'qlora':
                        setattr(module, name, QLoRALinear(child, r, alpha))
                    case 'dora':
                        lora_layer = LoRALinear(child, r, alpha)
                        dora_layer = LinearWithDoRAMerged(child, lora_layer, alpha)
                        setattr(module, name, dora_layer)
        else:
            replace_linear_with_lora(child, r, alpha, lora_type, target_names)
    return module


def check_quantization(model, original_weights_dict):
    """
    Verifies which layers are quantized, their ranges, and how close
    dequantized weights are to the original FP32 weights.

    Args:
        model: your QLoRA model
        original_weights_dict: dict mapping layer names to original FP32 tensors
    """
    print(f"{'Layer':50s} {'Dtype':6s} {'Min':6s} {'Max':6s} {'Deviation':10s}")
    print("-"*85)

    for name, layer in model.named_modules():
        # Only check LoRA-wrapped linear layers
        if hasattr(layer, "qweight"):
            q = layer.qweight
            dtype = str(q.dtype)
            qmin = int(q.min().item())
            qmax = int(q.max().item())

            # Reconstruct float
            dequant = q.float() * layer.scale

            # Original weight
            if name in original_weights_dict:
                original = original_weights_dict[name]
                deviation = torch.abs(original - dequant).mean().item()
            else:
                deviation = float("nan")

            print(f"{name:50s} {dtype:6s} {qmin:<6d} {qmax:<6d} {deviation:<10.4f}")


def qlora_memory(model):
    total = 0
    for n, p in model.named_parameters():
        if "qweight" in n:
            # count INT8 manually
            total += p.numel() * 1
        elif "scale" in n:
            total += p.numel() * 4
        elif p.requires_grad:  # LoRA adapters
            total += p.numel() * 2  # assuming FP16
        else:  # base FP16 layers that weren't quantized
            total += p.numel() * 2
    return total / 1024**2

