import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import replace_linear_with_lora, check_quantization, qlora_memory 
from Monitor import TrainingMonitor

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
model = replace_linear_with_lora(
    model, r=RANK, alpha=ALPHA, lora_type=LORA_TYPE, target_names=TARGET_NAMES
)

# ---------------------------
# SAVE ORIGINAL BASE WEIGHTS
# ---------------------------
original_weights = {}
for name, layer in model.named_modules():
    if hasattr(layer, "weight") and not layer.weight.requires_grad:
        original_weights[name] = layer.weight.clone()

# ---------------------------
# CHECK QUANTIZATION (QLoRA ONLY)
# ---------------------------
if LORA_TYPE.lower() == "qlora":
    print("\n=== QLoRA Quantization Check ===")
    check_quantization(model, original_weights)

# ---------------------------
# TRAINABLE PARAMETERS
# ---------------------------
trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
print(f"\nTotal trainable params: {sum(p for _,p in trainable)}")

# ---------------------------
# MEMORY ESTIMATE
# ---------------------------
if LORA_TYPE.lower() == "qlora":
    print(f"QLoRA model estimated memory (MB): {qlora_memory(model):.2f}")
else:
    # For LoRA, just sum parameters (FP16)
    total_bytes = sum(p.numel() * 2 for n,p in model.named_parameters())
    print(f"LoRA model estimated memory (MB, FP16): {total_bytes/1024**2:.2f}")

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
model.to(DEVICE)
model.train()

# ---------------------------
# OPTIMIZER
# ---------------------------
optimiser = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=2e-4
)

monitor = TrainingMonitor(model)

# ---------------------------
# TRAINING LOOP
# ---------------------------
for step in range(100):  # reduced steps for demo
    outputs = model(
        input_ids=inputs['input_ids'],
        attention_mask=inputs['attention_mask'],
        labels=inputs['input_ids']
    )
    loss = outputs.loss
    loss.backward()
    optimiser.step()
    optimiser.zero_grad()

    if step % 20 == 0:
        print(f"step {step} | loss {loss.item():.4f}")
        monitor.plot_gradients(title=f"Gradient Norms Step {step}")
        monitor.plot_weight_changes(title=f"Weight Changes Step {step}")
        monitor.plot_activations(title=f"Activation Norms Step {step}")

# 3. Print memory usage
monitor.print_memory()

# 4. Cleanup hooks after training
monitor.cleanup_hooks()
# ---------------------------
# INFERENCE
# ---------------------------
model.eval()
prompt = "The lambda calculus"
inputs = tokeniser(prompt, return_tensors="pt").to(DEVICE)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=20)
print("\nGenerated text:", tokeniser.decode(out[0]))

