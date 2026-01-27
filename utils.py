from lora import LoRALinear, QLoRALinear, DoRALinear
import torch.nn as nn
import torch


from torch.nn.utils.rnn import pad_sequence

# Replace linear layers in a model
def replace_linear_with_lora(model, r=4, alpha=1.0, lora_type='lora', target_names=None):
    """
    method: 'lora', 'qlora', or 'dora'
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            if target_names is None or name in target_names:
                if lora_type == 'dora':
                    # DoRA needs a LoRA layer first, then wraps it
                    lora_layer = LoRALinear(module, r=r, alpha=alpha)
                    # Freeze the base weights in the LoRA layer
                    lora_layer.weight.requires_grad = False
                    if lora_layer.bias is not None:
                        lora_layer.bias.requires_grad = False
                    # Create DoRA layer with original linear, lora_layer, and alpha
                    setattr(model, name, DoRALinear(module, lora_layer, alpha))
                elif lora_type == 'qlora':
                    setattr(model, name, QLoRALinear(module, r=r, alpha=alpha))
                else:  # lora
                    setattr(model, name, LoRALinear(module, r=r, alpha=alpha))
        else:
            replace_linear_with_lora(module, r=r, alpha=alpha, lora_type=lora_type, target_names=target_names)

    return model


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


def format_mmlu(example):
    question = example["question"]
    choices = example["choices"]
    answer = example["answer"]

    prompt = (
        f"Question: {question}\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n"
        f"Answer:"
    )

    label = ["A", "B", "C", "D"][answer]
    return prompt, label

def collate_fn(batch):
    input_ids = [item["input_ids"].detach().clone() for item in batch]
    labels = [item["labels"].detach().clone() for item in batch]

    # Pad sequences
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)

    # Attention mask: 1 for real tokens, 0 for padding
    attention_mask = (input_ids != 0).long()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
