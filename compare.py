import torch
import torch.nn.functional as F
import torch.nn as nn
from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import replace_linear_with_lora, check_quantization, qlora_memory 
from Monitor import TrainingMonitor, MultiModelMonitor
from peft import LoraConfig, get_peft_model, TaskType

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

hf_lora_model = deepcopy(model)

peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=RANK,
    lora_alpha=ALPHA,
    lora_dropout=0.0,
    target_modules=list(TARGET_NAMES),
    bias="none"
)

hf_lora_model = get_peft_model(hf_lora_model, peft_config)
hf_lora_model.print_trainable_parameters()

# Move models to device
lora_model = lora_model.to(DEVICE)
qlora_model = qlora_model.to(DEVICE)
dora_model = dora_model.to(DEVICE)
hf_lora_model = hf_lora_model.to(DEVICE)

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

original_weights_lora_hf = {}
for name, layer in hf_lora_model.named_modules():
    if hasattr(layer, "weight") and not layer.weight.requires_grad:
        original_weights_lora_hf[name] = layer.weight.clone()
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
models = [lora_model, qlora_model, dora_model, hf_lora_model]
names = ["LoRA", "QLoRA", "DoRA", "LoRA(HF)"]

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

