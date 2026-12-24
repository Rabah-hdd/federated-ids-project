"""
src/privacy.py - Meta Opacus DP-SGD Wrapper & Cumulative Privacy Accountant Utilities
Project: AEGIS-FL — Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Opacus RDPAccountant stores history as (noise_multiplier, sample_rate, num_steps)
AccountantHistory = List[Tuple[float, float, int]]


@dataclass
class DPConfig:
    """Configuration for local client-level Differential Privacy (DP-SGD)."""

    enabled: bool = False
    noise_multiplier: float = 0.8
    max_grad_norm: float = 1.0
    target_delta: float = 1e-5
    secure_mode: bool = False  # Set True only if using torchcsprng in production


def validate_model_for_dp(model: nn.Module) -> nn.Module:
    """
    Verifies that every layer in the model is Opacus-compatible (e.g. LayerNorm, no BatchNorm).
    Automatically fixes incompatible modules if any are found.
    """
    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        model = ModuleValidator.fix(model)
    return model


def attach_privacy_engine(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    dp_config: DPConfig,
    prior_history: Optional[AccountantHistory] = None,
) -> Tuple[PrivacyEngine, nn.Module, torch.optim.Optimizer, DataLoader]:
    """
    Wraps the PyTorch model, optimizer, and DataLoader with Opacus PrivacyEngine
    using Poisson sampling and Rényi-DP (RDP) accounting.

    If `prior_history` is provided, the accountant restores previous rounds'
    (noise_multiplier, sample_rate, num_steps) entries so `get_epsilon()` reports
    the true cumulative privacy budget across federated rounds.
    """
    model = validate_model_for_dp(model)
    privacy_engine = PrivacyEngine(
        accountant="rdp",
        secure_mode=dp_config.secure_mode,
    )

    if prior_history:
        privacy_engine.accountant.history = list(prior_history)

    private_model, private_optimizer, private_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=dp_config.noise_multiplier,
        max_grad_norm=dp_config.max_grad_norm,
    )
    return privacy_engine, private_model, private_optimizer, private_loader


def get_accountant_history(privacy_engine: PrivacyEngine) -> AccountantHistory:
    """Returns a shallow copy of the RDP accountant history for cross-round persistence."""
    return list(privacy_engine.accountant.history)


def unwrap_model(model: nn.Module) -> nn.Module:
    """
    Returns the underlying raw nn.Module if wrapped by Opacus GradSampleModule,
    preventing '_module.' state_dict key mismatches during Flower serialization.
    """
    return getattr(model, "_module", model)


def cleanup_privacy_hooks(model: nn.Module) -> nn.Module:
    """
    Removes Opacus GradSampleModule hooks (if attached) and returns the raw nn.Module.
    Safe to call in a `finally:` block after every local training round.
    """
    if hasattr(model, "remove_hooks"):
        model.remove_hooks()
    return unwrap_model(model)


def compute_privacy_budget(privacy_engine: PrivacyEngine, target_delta: float = 1e-5) -> float:
    """Returns the cumulative Rényi-DP epsilon (ε) spent at the given delta (δ)."""
    if not privacy_engine.accountant.history:
        return 0.0
    return float(privacy_engine.get_epsilon(delta=target_delta))


if __name__ == "__main__":
    # Standalone 2-round cumulative DP-SGD verification on RTX 4060 / CPU
    from model import IDSModel, get_device

    device = get_device(prefer_cuda=True)
    net = IDSModel(input_dim=77, num_classes=15).to(device)

    dummy_x = torch.randn(2048, 77)
    dummy_y = torch.randint(0, 15, (2048,))
    loader = DataLoader(
        torch.utils.data.TensorDataset(dummy_x, dummy_y),
        batch_size=512,
        shuffle=True,
    )
    cfg = DPConfig(enabled=True, noise_multiplier=0.8, max_grad_norm=1.0, target_delta=1e-5)
    criterion = nn.CrossEntropyLoss()

    history: AccountantHistory = []
    epsilons: List[float] = []

    for rnd in (1, 2):
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        engine, p_net, p_opt, p_loader = attach_privacy_engine(
            net, opt, loader, cfg, prior_history=history
        )
        try:
            p_net.train()
            for bx, by in p_loader:
                bx, by = bx.to(device), by.to(device)
                p_opt.zero_grad()
                loss = criterion(p_net(bx), by)
                loss.backward()
                p_opt.step()

            eps = compute_privacy_budget(engine, cfg.target_delta)
            history = get_accountant_history(engine)
            epsilons.append(eps)
            print(f"[OK] Round {rnd} | Cumulative ε = {eps:.4f} (δ = {cfg.target_delta}, history_len={len(history)})")
        finally:
            net = cleanup_privacy_hooks(p_net)

    assert epsilons[1] > epsilons[0], (
        f"Cumulative epsilon failed to increase across rounds: {epsilons}"
    )
    print(f"[OK] Monotonicity verified: Round 1 ({epsilons[0]:.4f}) < Round 2 ({epsilons[1]:.4f})")
    print(f"[OK] Clean unwrapped keys: {list(net.state_dict().keys())[:2]}")
