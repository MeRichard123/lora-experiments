import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
from copy import deepcopy
from lora import LoRALinear, QLoRALinear, DoRALinear

def shorten_layer_name(name, keep_last=2):
    parts = name.split(".")
    return ".".join(parts[-keep_last:])

class TrainingMonitor:
    def __init__(self, model):
        self.model = model
        self.initial_state = {
            n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad
        }
        self.activation_tracker = {}
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for name, layer in self.model.named_modules():
            if isinstance(layer, (nn.Linear,  # include base layers if needed
                                  LoRALinear, 
                                  QLoRALinear, 
                                  DoRALinear)):
                hook = layer.register_forward_hook(self._hook_fn(name))
                self.hooks.append(hook)

    def _hook_fn(self, name):
        def fn(module, input, output):
            self.activation_tracker[name] = output.detach().norm().item()
        return fn

    def plot_gradients(self, title="Gradient Norms"):
        grads = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grads[name] = param.grad.norm().item()

        if not grads:
            print("No gradients yet.")
            return

        names, values = list(grads.keys()), list(grads.values())
        plt.figure(figsize=(10,4))
        plt.bar(range(len(values)), values)
        plt.xticks(range(len(values)), names, rotation=90)
        plt.ylabel("Gradient Norm")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    def plot_weight_changes(self, title="Weight Updates"):
        deltas = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                delta = (param - self.initial_state[name]).norm().item()
                deltas[name] = delta

        names, values = list(deltas.keys()), list(deltas.values())
        plt.figure(figsize=(10,4))
        plt.bar(range(len(values)), values)
        plt.xticks(range(len(values)), names, rotation=90)
        plt.ylabel("Weight Change Norm")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    def plot_activations(self, title="Activation Norms"):
        if not self.activation_tracker:
            print("No activations tracked yet.")
            return

        names, values = list(self.activation_tracker.keys()), list(self.activation_tracker.values())
        plt.figure(figsize=(10,4))
        plt.bar(range(len(values)), values)
        plt.xticks(range(len(values)), names, rotation=90)
        plt.ylabel("Activation Norm")
        plt.title(title)
        plt.tight_layout()
        plt.show()

    def print_memory(self):
        print(f"{'Layer':40s} {'Params (kB)':>12s}")
        print("-"*55)
        for name, p in self.model.named_parameters():
            size_kb = p.numel() * p.element_size() / 1024
            print(f"{name:40s} {size_kb:12.2f}")

    def cleanup_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

class MultiModelMonitor:
    def __init__(self, models, model_names, inputs):
        """
        Args:
            models: list of models (LoRA, QLoRA, DoRA)
            model_names: list of corresponding names
            inputs: one batch of inputs for forward pass
        """
        self.models = models
        self.names = model_names
        self.inputs = inputs
        self.metrics = {name: {} for name in model_names}  # store grads, weight change, activation

        # Save initial weights
        self.initial_states = [
            {n: p.clone().detach() for n,p in model.named_parameters() if p.requires_grad}
            for model in models
        ]

    def step(self, optimizers):
        """
        Perform one forward-backward step and collect metrics
        """
        for i, model in enumerate(self.models):
            model.train()
            optimizer = optimizers[i]

            outputs = model(**self.inputs, labels=self.inputs['input_ids'])
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Collect metrics
            name = self.names[i]
            grads = {}
            changes = {}
            activations = {}

            # Grad norms and weight changes
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    grads[n] = p.grad.norm().item()
                    if n in self.initial_states[i]:
                        changes[n] = (p - self.initial_states[i][n]).norm().item()

            # Activations
            activations = {}
            hooks = []
            for layer_name, layer in model.named_modules():
                if isinstance(layer, (nn.Linear, LoRALinear, QLoRALinear, DoRALinear)):
                    def make_hook(name):
                        def hook_fn(module, input, output):
                            activations[name] = output.detach().norm().item()
                        return hook_fn
                    hooks.append(layer.register_forward_hook(make_hook(layer_name)))

            # Run forward again to capture activations
            model(**self.inputs)
            for h in hooks:
                h.remove()

            # Calculate memory and parameter counts
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            # Calculate memory in MB
            total_memory = 0
            trainable_memory = 0
            for n, p in model.named_parameters():
                # Handle QLoRA quantization - qweight is int8 (1 byte)
                if 'qweight' in n:
                    size_bytes = p.numel() * 1  # int8 = 1 byte
                else:
                    size_bytes = p.numel() * p.element_size()
                
                total_memory += size_bytes
                if p.requires_grad:
                    trainable_memory += size_bytes

            # Save metrics
            self.metrics[name]['grads'] = grads
            self.metrics[name]['changes'] = changes
            self.metrics[name]['activations'] = activations
            self.metrics[name]['loss'] = loss.item()
            self.metrics[name]['total_params'] = total_params
            self.metrics[name]['trainable_params'] = trainable_params
            self.metrics[name]['total_memory_mb'] = total_memory / (1024**2)
            self.metrics[name]['trainable_memory_mb'] = trainable_memory / (1024**2)

    def plot_comparison(self, keep_last=2, figures_dir='figures'):
        """
        Plot all metrics for all models in one figure and save to figures directory
        """
        # Ensure figures directory exists
        os.makedirs(figures_dir, exist_ok=True)
        
        # Map metric names to file names
        file_names = {
            'grads': 'grads.png',
            'changes': 'changes.png',
            'activations': 'activations.png',
            'memory': 'memory.png',
            'parameters': 'parameters.png'
        }
        
        # Plot layer-wise metrics
        for metric_name in ['grads', 'changes', 'activations']:
            plt.figure(figsize=(12,6))
            
            # Collect all layer names across all models for this metric
            all_names = set()
            for model_name in self.names:
                metric = self.metrics[model_name][metric_name]
                all_names.update(metric.keys())
            
            # Sort names for consistent ordering
            all_names = sorted(list(all_names))
            short_names = [shorten_layer_name(n, keep_last) for n in all_names]
            
            # Plot each model
            for model_name in self.names:
                metric = self.metrics[model_name][metric_name]
                # Align values with all_names (use 0 if layer not present in this model)
                values = [metric.get(name, 0.0) for name in all_names]
                plt.plot(range(len(values)), values, marker='o', label=model_name)

            plt.xticks(range(len(all_names)), short_names, rotation=90)
            plt.ylabel(metric_name.replace('_',' ').title())
            plt.title(f"Comparison of {metric_name.replace('_',' ').title()}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Save figure instead of showing
            file_path = os.path.join(figures_dir, file_names[metric_name])
            plt.savefig(file_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved {file_path}")
        
        # Plot memory comparison
        plt.figure(figsize=(10,6))
        model_names = self.names
        total_memory = [self.metrics[name]['total_memory_mb'] for name in model_names]
        trainable_memory = [self.metrics[name]['trainable_memory_mb'] for name in model_names]
        
        x = range(len(model_names))
        width = 0.35
        plt.bar([i - width/2 for i in x], total_memory, width, label='Total Memory', alpha=0.8)
        plt.bar([i + width/2 for i in x], trainable_memory, width, label='Trainable Memory', alpha=0.8)
        plt.xlabel('Model')
        plt.ylabel('Memory (MB)')
        plt.title('Memory Usage Comparison')
        plt.xticks(x, model_names)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        file_path = os.path.join(figures_dir, file_names['memory'])
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved {file_path}")
        
        # Plot parameter count comparison
        plt.figure(figsize=(10,6))
        total_params = [self.metrics[name]['total_params'] for name in model_names]
        trainable_params = [self.metrics[name]['trainable_params'] for name in model_names]
        
        x = range(len(model_names))
        width = 0.35
        plt.bar([i - width/2 for i in x], [p/1e6 for p in total_params], width, label='Total Parameters', alpha=0.8)
        plt.bar([i + width/2 for i in x], [p/1e6 for p in trainable_params], width, label='Trainable Parameters', alpha=0.8)
        plt.xlabel('Model')
        plt.ylabel('Parameters (Millions)')
        plt.title('Parameter Count Comparison')
        plt.xticks(x, model_names)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        file_path = os.path.join(figures_dir, file_names['parameters'])
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved {file_path}")
        
        # Print summary statistics
        print("\n=== Summary Statistics ===")
        for name in model_names:
            print(f"\n{name}:")
            print(f"  Loss: {self.metrics[name]['loss']:.4f}")
            print(f"  Total Parameters: {self.metrics[name]['total_params']:,}")
            print(f"  Trainable Parameters: {self.metrics[name]['trainable_params']:,}")
            print(f"  Total Memory: {self.metrics[name]['total_memory_mb']:.2f} MB")
            print(f"  Trainable Memory: {self.metrics[name]['trainable_memory_mb']:.2f} MB")

