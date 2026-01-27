import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import replace_linear_with_lora, check_quantization, qlora_memory, format_mmlu, collate_fn 
from Monitor import TrainingMonitor
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from tensorboardX import SummaryWriter
import math

ds = load_dataset("cais/mmlu", "all")

train_ds = ds["test"].shuffle(seed=42).select(range(1000))
eval_ds  = ds["test"].shuffle(seed=123).select(range(200))


# ---------------------------
# CONFIGURATION
# ---------------------------
MODEL_NAME = "EleutherAI/gpt-neo-125M"
LORA_TYPE = "dora"   # "lora" or "qlora"
TARGET_NAMES = {"q_proj", "k_proj", "v_proj", "out_proj"}
RANK = 8
ALPHA = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

run_name = f"{MODEL_NAME.split('/')[-1]}_{LORA_TYPE}_r{RANK}_a{ALPHA}"
writer = SummaryWriter(log_dir=f"runs/{run_name}")


writer.add_text("config/model", MODEL_NAME)
writer.add_text("config/lora_type", LORA_TYPE)
writer.add_text("config/target_modules", ", ".join(TARGET_NAMES))
writer.add_scalar("config/rank", RANK)
writer.add_scalar("config/alpha", ALPHA)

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


def tokenize_mmlu(example):
    # format_mmlu returns (prompt_text, answer_text)
    prompt, label = format_mmlu(example)
    full_text = prompt + " " + label
    enc = tokeniser(full_text, truncation=True)

    labels = enc["input_ids"].copy()

    prompt_len = len(tokeniser(prompt, truncation=False)["input_ids"])
    labels[:prompt_len] = [-100] * prompt_len

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": [1]*len(enc["input_ids"]),
        "labels": labels
    }

def log_lora_weight_norms(model, writer, step):
    for name, module in model.named_modules():
        if hasattr(module, "lora_A"):
            writer.add_scalar(
                f"lora/{name}/A_norm",
                module.lora_A.weight.norm().item(),
                step
            )
            writer.add_scalar(
                f"lora/{name}/B_norm",
                module.lora_B.weight.norm().item(),
                step
            )

# ---------------------------
# SAMPLE TRAINING DATA
# ---------------------------
train_ds = train_ds.map(tokenize_mmlu)
eval_ds = eval_ds.map(tokenize_mmlu)

train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
eval_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collate_fn)
eval_loader  = DataLoader(eval_ds, batch_size=4, collate_fn=collate_fn)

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

model.train()

global_step = 0
num_epochs = 20

for epoch in range(num_epochs):
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for step, batch in enumerate(pbar,1):
        batch = {k: v.to(DEVICE) for k,v in batch.items()}

        out = model(**batch)
        loss = out.loss
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, model.parameters()),
            max_norm=1e9
        )

        optimiser.step()
        optimiser.zero_grad()
        
        running_loss += loss.item()
        avg_loss = running_loss / step

        # ---- TensorBoard scalars
        writer.add_scalar("train/loss_step", loss.item(), global_step)
        writer.add_scalar("train/loss_avg", avg_loss, global_step)
        writer.add_scalar("train/grad_norm", grad_norm, global_step)
        writer.add_scalar(
            "train/lr",
            optimiser.param_groups[0]["lr"],
            global_step
        )

        pbar.set_postfix(loss=f"{avg_loss:.4f}")
        global_step += 1

        if global_step % 100 == 0:
            log_lora_weight_norms(model, writer, global_step)
        if avg_loss < 0.001: # early stopping
            break
    if avg_loss < 0.001:
        break
    writer.add_scalar("train/loss_epoch", avg_loss, epoch)

# 3. Print memory usage
# monitor.print_memory()

# 4. Cleanup hooks after training
monitor.cleanup_hooks()
# ---------------------------
# INFERENCE
# ---------------------------
model.eval()
correct = 0
total = 0
eval_loss = 0.0

with torch.no_grad():
    for batch in eval_loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}

        out = model(**batch)
        logits = out.logits
        loss = out.loss

        preds = logits[:, -1].argmax(dim=-1)
        labels = batch["labels"][:, -1]

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        eval_loss += loss.item()

accuracy = correct / total
eval_loss /= len(eval_loader)

writer.add_scalar("eval/accuracy", accuracy, epoch)
writer.add_scalar("eval/loss", eval_loss, epoch)

print(f"Eval | accuracy {accuracy:.6f} | loss {eval_loss:.4f}")

writer.close()


# tensorboard --logdir runs
