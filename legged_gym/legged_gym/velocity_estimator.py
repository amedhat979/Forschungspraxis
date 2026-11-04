"""Standalone causal GRU velocity estimator and checkpoint loading helpers."""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn


class VelocityEstimator(nn.Module):
    """GRU -> MLP estimator with training-set input normalization included."""

    def __init__(
        self,
        input_dim: int = 42,
        hidden_size: int = 64,
        mlp_hidden_size: int = 32,
        output_dim: int = 2,
        input_mean: Optional[Tensor] = None,
        input_std: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)
        self.mlp_hidden_size = int(mlp_hidden_size)
        self.output_dim = int(output_dim)

        if input_mean is None:
            input_mean = torch.zeros(self.input_dim, dtype=torch.float32)
        if input_std is None:
            input_std = torch.ones(self.input_dim, dtype=torch.float32)
        self.register_buffer("input_mean", input_mean.detach().float().reshape(self.input_dim))
        self.register_buffer("input_std", input_std.detach().float().reshape(self.input_dim))

        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, self.mlp_hidden_size),
            nn.ELU(),
            nn.Linear(self.mlp_hidden_size, self.output_dim),
        )

    def initial_hidden(self, batch_size: int, device=None, dtype=None) -> Tensor:
        parameter = next(self.parameters())
        return torch.zeros(
            1,
            int(batch_size),
            self.hidden_size,
            device=device if device is not None else parameter.device,
            dtype=dtype if dtype is not None else parameter.dtype,
        )

    def normalize(self, inputs: Tensor) -> Tensor:
        if inputs.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} input features, got shape {tuple(inputs.shape)}"
            )
        return (inputs - self.input_mean) / self.input_std

    def forward_sequence(
        self, inputs: Tensor, hidden: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Predict a causal sequence from ``[batch, time, 42]`` raw inputs."""
        if inputs.ndim != 3:
            raise ValueError(f"Expected [batch, time, features], got {tuple(inputs.shape)}")
        if hidden is None:
            hidden = self.initial_hidden(inputs.shape[0], inputs.device, inputs.dtype)
        recurrent, updated_hidden = self.gru(self.normalize(inputs), hidden)
        return self.head(recurrent), updated_hidden

    def step(
        self, inputs: Tensor, hidden: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Predict one timestep from ``[batch, 42]`` and return updated hidden state."""
        if inputs.ndim != 2:
            raise ValueError(f"Expected [batch, features], got {tuple(inputs.shape)}")
        predictions, updated_hidden = self.forward_sequence(inputs.unsqueeze(1), hidden)
        return predictions[:, 0], updated_hidden

    def forward(
        self, inputs: Tensor, hidden: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        return self.forward_sequence(inputs, hidden)

    def model_config(self) -> Dict[str, int]:
        return {
            "input_dim": self.input_dim,
            "hidden_size": self.hidden_size,
            "mlp_hidden_size": self.mlp_hidden_size,
            "output_dim": self.output_dim,
        }


def load_velocity_estimator(
    checkpoint_path: Union[str, Path], device: Union[str, torch.device] = "cpu"
) -> Tuple[VelocityEstimator, dict]:
    """Load a best-model checkpoint for deployment-style stateful inference."""
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model = VelocityEstimator(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def load_normalization(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return data["mean"].astype(np.float32), data["std"].astype(np.float32)
