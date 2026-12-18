"""
src/privacy.py - Meta Opacus DP-SGD Wrapper & Privacy Accountant Utilities
Project: Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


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
) -> Tuple[PrivacyEngine, nn.Module, torch.optim.Optimizer, DataLoader]:
    """
    Wraps the PyTorch model, optimizer, and DataLoader with Opacus PrivacyEngine
    using Poisson sampling for mathematically valid DP-SGD accounting.
    """
    model = validate_model_for_dp(model)
    privacy_engine = PrivacyEngine(secure_mode=dp_config.secure_mode)

    private_model, private_optimizer, private_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=dp_config.noise_multiplier,
        max_grad_norm=dp_config.max_grad_norm,
    )
    return privacy_engine, private_model, private_optimizer, private_loader


def unwrap_model(model: nn.Module) -> nn.Module:
    """
    Returns the underlying raw nn.Module if wrapped by Opacus GradSampleModule,
    preventing '_module.' state_dict key mismatches during Flower serialization.
    """
    return getattr(model, "_module", model)


def compute_privacy_budget(privacy_engine: PrivacyEngine, target_delta: float = 1e-5) -> float:
    """Returns the current Rényi-DP epsilon (ε) spent at the given delta (δ)."""
    return float(privacy_engine.get_epsilon(delta=target_delta))


if __name__ == "__main__":
    # Quick standalone verification on RTX 4060 / CPU
    from model import IDSModel, get_device

    device = get_device(prefer_cuda=True)
    net = IDSModel(input_dim=77, num_classes=15).to(device)

    dummy_x = torch.randn(2048, 77)
    dummy_y = torch.randint(0, 15, (2048,))
    loader = DataLoader(torch.utils.data.TensorDataset(dummy_x, dummy_y), batch_size=512, shuffle=True)

    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    cfg = DPConfig(enabled=True, noise_multiplier=0.8, max_grad_norm=1.0, target_delta=1e-5)

    engine, p_net, p_opt, p_loader = attach_privacy_engine(net, opt, loader, cfg)
    criterion = nn.CrossEntropyLoss()

    p_net.train()
    for bx, by in p_loader:
        bx, by = bx.to(device), by.to(device)
        p_opt.zero_grad()
        loss = criterion(p_net(bx), by)
        loss.backward()
        p_opt.step()

    eps = compute_privacy_budget(engine, cfg.target_delta)
    raw_net = unwrap_model(p_net)
    print(f"[OK] Opacus DP-SGD verified on {device} | 1-epoch ε = {eps:.4f} (δ = {cfg.target_delta})")
    print(f"[OK] Unwrapped state_dict keys clean: {list(raw_net.state_dict().keys())[:2]}")
