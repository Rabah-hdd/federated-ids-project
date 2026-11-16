"""
src/model.py - Deep Tabular Neural Network & Flower Serialization Utilities
Project: Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Dataset: UNB CICIDS2017 (78 Standardized Flow Features)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
Privacy Target: Meta Opacus v1.6.0 DP-SGD Compatible (LayerNorm)
"""

from __future__ import annotations

from collections import OrderedDict
from typing import List, Sequence, Tuple
import gc

import numpy as np
import torch
import torch.nn as nn


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    Configures and returns the optimal PyTorch execution device.
    Enables Ada Lovelace TensorFloat-32 (TF32) acceleration on RTX 4060 GPUs.
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        # Enable TensorFloat-32 (TF32) on RTX 4060 Tensor Cores for faster matrix math
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return device
    return torch.device("cpu")


def clear_vram(device: torch.device | None = None) -> None:
    """
    Explicitly releases unused cached blocks in the 8GB VRAM buffer
    and triggers Python garbage collection between federated rounds.
    """
    gc.collect()
    if (device is None or device.type == "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


class IDSModel(nn.Module):
    """
    Deep Tabular Multi-Layer Perceptron (78 -> 128 -> 64 -> num_classes)
    for Network Intrusion Detection.

    Why LayerNorm instead of BatchNorm1d:
    -------------------------------------
    Opacus (DP-SGD) computes per-sample gradients to clip each flow record's
    individual contribution (C = 1.0). BatchNorm1d computes statistics across
    the entire mini-batch, coupling samples together and raising an Opacus
    IncompatibleModuleException. LayerNorm normalizes across the 78 features
    strictly within each individual sample, preserving mathematical privacy
    guarantees while stabilizing gradient descent.
    """

    def __init__(
        self,
        input_dim: int = 78,
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = 2,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        layers: List[nn.Module] = []
        in_features = input_dim

        for hidden_dim in self.hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_features, hidden_dim, bias=True),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=False),  # inplace=False is required by Opacus backward hooks
                    nn.Dropout(p=dropout_rate),
                ]
            )
            in_features = hidden_dim

        # Output layer produces raw unnormalized logits for nn.CrossEntropyLoss
        layers.append(nn.Linear(in_features, num_classes, bias=True))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        """Applies Kaiming (He) normal initialization suited for ReLU layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits of shape (batch_size, num_classes)."""
        return self.network(x)


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """
    Extracts model parameters as detached CPU NumPy arrays for Flower gRPC transport.
    """
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: Sequence[np.ndarray]) -> None:
    """
    Loads aggregated NumPy parameter arrays from the Flower server back into
    the local PyTorch model while preserving the target GPU device and dtype.
    """
    state_keys = list(model.state_dict().keys())
    if len(state_keys) != len(parameters):
        raise ValueError(
            f"Parameter length mismatch: model expects {len(state_keys)} tensors, "
            f"received {len(parameters)}."
        )

    current_state = model.state_dict()
    new_state_dict = OrderedDict()
    for key, ndarray in zip(state_keys, parameters):
        target_tensor = current_state[key]
        new_state_dict[key] = torch.as_tensor(
            ndarray,
            dtype=target_tensor.dtype,
            device=target_tensor.device,
        )

    model.load_state_dict(new_state_dict, strict=True)


def verify_model_on_gpu(
    input_dim: int = 78,
    num_classes: int = 2,
    batch_size: int = 1024,
) -> Tuple[torch.device, int, Tuple[int, ...]]:
    """
    Runs a quick hardware sanity check on the RTX 4060 (or CPU fallback)
    to verify tensor allocation, forward/backward passes, and parameter serialization.
    """
    device = get_device(prefer_cuda=True)
    model = IDSModel(input_dim=input_dim, num_classes=num_classes).to(device)

    # Create synthetic batch matching standardized CICIDS2017 flow matrix
    dummy_x = torch.randn(batch_size, input_dim, device=device, dtype=torch.float32)
    dummy_y = torch.randint(0, num_classes, (batch_size,), device=device, dtype=torch.long)

    criterion = nn.CrossEntropyLoss()
    logits = model(dummy_x)
    loss = criterion(logits, dummy_y)
    loss.backward()

    # Verify Flower serialization round-trip
    extracted = get_parameters(model)
    set_parameters(model, extracted)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out_shape = tuple(logits.shape)

    del dummy_x, dummy_y, logits, loss
    clear_vram(device)

    return device, total_params, out_shape


if __name__ == "__main__":
    dev, param_count, shape = verify_model_on_gpu(input_dim=78, num_classes=2, batch_size=1024)
    print(f"[OK] IDSModel verified on device: {dev}")
    print(f"[OK] Trainable parameters: {param_count:,}")
    print(f"[OK] Output logits shape for batch=1024: {shape}")
