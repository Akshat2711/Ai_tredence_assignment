"""
Self-Pruning Neural Network — Tredence AI Engineering Case Study
Author: Akshat
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────────────────────
# PART 1: PrunableLinear Layer
# ─────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns to prune itself.

    Each weight has an associated learnable gate_score. During the forward
    pass, gates = sigmoid(gate_scores) are multiplied element-wise with the
    weights. When a gate approaches 0, the corresponding weight is effectively
    removed from the network. The L1 penalty on gates (added externally) drives
    gates toward exactly 0, producing a sparse network.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias — same as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores — one per weight element
        # Initialised to 0 so sigmoid(0) = 0.5 (all gates half-open at start)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming initialisation for weights (standard best practice)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: squeeze gate_scores into [0, 1] via sigmoid
        gates = torch.sigmoid(self.gate_scores)          # shape: (out, in)

        # Step 2: element-wise multiply weights with their gates
        pruned_weights = self.weight * gates             # shape: (out, in)

        # Step 3: standard linear operation — gradients flow through both
        #         self.weight and self.gate_scores automatically
        return F.linear(x, pruned_weights, self.bias)

    def sparsity(self, threshold: float = 1e-2) -> float:
        """Return fraction of gates whose value is below threshold."""
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            return (gates < threshold).float().mean().item()


# ─────────────────────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32x32x3 images, 10 classes).
    All linear layers are replaced with PrunableLinear.
    """

    def __init__(self):
        super().__init__()
        # CIFAR-10: 3 x 32 x 32 = 3072 input features
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, 10)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)           # flatten
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gate values across every PrunableLinear layer.
        Minimising this term drives gates toward 0 (true L1 sparsity).
        """
        total = torch.tensor(0.0, requires_grad=True)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total = total + gates.sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Weighted-average sparsity across all prunable layers."""
        pruned, total = 0, 0
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, PrunableLinear):
                    gates = torch.sigmoid(module.gate_scores)
                    pruned += (gates < threshold).sum().item()
                    total += gates.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> np.ndarray:
        """Collect all gate values as a flat numpy array (for histogram)."""
        vals = []
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, PrunableLinear):
                    vals.append(torch.sigmoid(module.gate_scores).cpu().numpy().ravel())
        return np.concatenate(vals)


# ─────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────

def get_loaders(batch_size: int = 256):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False, num_workers=2)
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────
# PART 3: Training Loop
# ─────────────────────────────────────────────────────────────

def train(lam: float,
          epochs: int = 25,
          lr: float = 1e-3,
          device: str = "cpu") -> dict:
    """
    Train a SelfPruningNet with sparsity weight λ = lam.
    Returns a dict with test_accuracy and sparsity_level.
    """
    train_loader, test_loader = get_loaders()
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n{'='*55}")
    print(f"  Training with λ = {lam}")
    print(f"{'='*55}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            logits = model(images)
            cls_loss = F.cross_entropy(logits, labels)

            # ── PART 2: Total Loss = Classification + λ * Sparsity ──
            sp_loss = model.sparsity_loss()
            loss = cls_loss + lam * sp_loss

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        if epoch % 5 == 0:
            sparsity = model.overall_sparsity()
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Loss: {running_loss/len(train_loader):.4f} | "
                  f"Sparsity: {sparsity*100:.1f}%")

    # ── Evaluation ──
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total * 100
    sparsity = model.overall_sparsity() * 100
    gate_vals = model.all_gate_values()

    print(f"\n  → Test Accuracy : {acc:.2f}%")
    print(f"  → Sparsity Level: {sparsity:.1f}%")

    return {"lambda": lam, "accuracy": acc,
            "sparsity": sparsity, "gate_vals": gate_vals, "model": model}


# ─────────────────────────────────────────────────────────────
# Main: sweep λ values, collect results, plot
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Three λ values: low / medium / high
    lambdas = [1e-5, 1e-4, 1e-3]
    results = [train(lam=lam, epochs=25, device=device) for lam in lambdas]

    # ── Results Table ──
    print("\n" + "="*55)
    print(f"  {'Lambda':<12} {'Test Acc (%)':<16} {'Sparsity (%)'}")
    print("="*55)
    for r in results:
        print(f"  {r['lambda']:<12.0e} {r['accuracy']:<16.2f} {r['sparsity']:.1f}")
    print("="*55)

    # ── Gate Distribution Plot (best model = highest accuracy) ──
    best = max(results, key=lambda r: r["accuracy"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Gate Value Distributions for Different λ Values", fontsize=14)

    for ax, r in zip(axes, results):
        ax.hist(r["gate_vals"], bins=80, color="steelblue", edgecolor="none", alpha=0.85)
        ax.set_title(f"λ = {r['lambda']:.0e}\nAcc={r['accuracy']:.1f}%  "
                     f"Sparsity={r['sparsity']:.1f}%")
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")
        ax.set_xlim(0, 1)

    plt.tight_layout()
    plt.savefig("gate_distributions.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved: gate_distributions.png")
