import torch
import torch.nn.functional as F
import torch.nn as nn
from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import replace_linear_with_lora, check_quantization, qlora_memory 
from Monitor import TrainingMonitor, MultiModelMonitor

# ---------------------------
# CONFIGURATION
# ---------------------------
MODEL_NAME = "EleutherAI/gpt-neo-125M"
LORA_TYPE = "dora"   # "lora" or "qlora"
TARGET_NAMES = {"q_proj", "k_proj", "v_proj", "out_proj"}
RANK = 8
ALPHA = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------
# LOAD MODEL & TOKENIZER
# ---------------------------
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
tokeniser = AutoTokenizer.from_pretrained(MODEL_NAME)
tokeniser.pad_token = tokeniser.eos_token
model.config.pad_token_id = tokeniser.eos_token_id

# Freeze all base model params
for param in model.parameters():
    param.requires_grad = False

# ---------------------------
# APPLY LORA / QLORA
# ---------------------------
# Create separate copies of the model for each LoRA variant
lora_model = replace_linear_with_lora(
    deepcopy(model), r=RANK, alpha=ALPHA, lora_type='lora', target_names=TARGET_NAMES
)
qlora_model = replace_linear_with_lora(
    deepcopy(model), r=RANK, alpha=ALPHA, lora_type='qlora', target_names=TARGET_NAMES
)

dora_model = replace_linear_with_lora(
    deepcopy(model), r=RANK, alpha=ALPHA, lora_type='dora', target_names=TARGET_NAMES
)

# Move models to device
lora_model = lora_model.to(DEVICE)
qlora_model = qlora_model.to(DEVICE)
dora_model = dora_model.to(DEVICE)

# ---------------------------
# SAVE ORIGINAL BASE WEIGHTS
# ---------------------------
original_weights_lora = {}
for name, layer in lora_model.named_modules():
    if hasattr(layer, "weight") and not layer.weight.requires_grad:
        original_weights_lora[name] = layer.weight.clone()

original_weights_qlora = {}
for name, layer in lora_model.named_modules():
    if hasattr(layer, "weight") and not layer.weight.requires_grad:
        original_weights_lora[name] = layer.weight.clone()

original_weights_dora = {}
for name, layer in lora_model.named_modules():
    if hasattr(layer, "weight") and not layer.weight.requires_grad:
        original_weights_lora[name] = layer.weight.clone()

# ---------------------------
# SAMPLE TRAINING DATA
# ---------------------------
texts = [
    "The lambda calculus is a formal system.",
    "LoRA fine-tuning updates low-rank matrices.",
    "Neural networks approximate functions."
]
inputs = tokeniser(texts, return_tensors="pt", padding=True, truncation=True)
inputs = {k: v.to(DEVICE) for k, v in inputs.items()}



# Assume you have your 3 models: lora_model, qlora_model, dora_model
models = [lora_model, qlora_model, dora_model]
names = ["LoRA", "QLoRA", "DoRA"]

# Optimizers
optimizers = [
    torch.optim.AdamW(filter(lambda p: p.requires_grad, m.parameters()), lr=2e-4)
    for m in models
]

# Create monitor
monitor = MultiModelMonitor(models, names, inputs)

# Run one step and collect metrics
monitor.step(optimizers)

# Plot comparison
monitor.plot_comparison()

