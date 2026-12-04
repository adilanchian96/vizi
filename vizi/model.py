"""Recurrent baseline and discrete-grid active-search models."""

import torch
from torch import nn
from torch.nn import functional as F

from .stimuli import GRID_SIZE


def extract_grid_crops(pixels, grid_size=GRID_SIZE):
    """Split a batch of images into row-major grid crops."""
    if pixels.ndim != 4:
        raise ValueError("pixels must have shape [batch, channels, height, width]")
    batch, channels, height, width = pixels.shape
    if height % grid_size or width % grid_size:
        raise ValueError("Image size must divide evenly into the grid")
    cell_height = height // grid_size
    cell_width = width // grid_size
    crops = []
    for row in range(grid_size):
        top = row * cell_height
        for column in range(grid_size):
            left = column * cell_width
            crops.append(
                pixels[
                    :,
                    :,
                    top : top + cell_height,
                    left : left + cell_width,
                ]
            )
    return torch.stack(crops, dim=1)


def make_coarse_preview(pixels, preview_size):
    """Downsample then upsample so local shape is hard to resolve."""
    if preview_size < 1:
        raise ValueError("preview_size must be positive")
    height, width = pixels.shape[-2], pixels.shape[-1]
    if preview_size > height or preview_size > width:
        raise ValueError("preview_size must be <= the image dimensions")
    if preview_size == height and preview_size == width:
        return pixels
    low_res = F.interpolate(
        pixels,
        size=(preview_size, preview_size),
        mode="area",
    )
    return F.interpolate(
        low_res,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )


class RecurrentVisualSearch(nn.Module):
    def __init__(self, hidden_size=64, max_steps=12):
        super().__init__()
        if hidden_size < 1 or max_steps < 1:
            raise ValueError("hidden_size and max_steps must be positive")
        self.architecture = "recurrent"
        self.max_steps = max_steps
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_size, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.input_projection = nn.Linear(hidden_size, hidden_size)
        self.recurrent = nn.GRUCell(hidden_size, hidden_size)
        self.readout = nn.Linear(hidden_size, 1)

    def forward(self, pixels):
        embedding = torch.relu(self.input_projection(self.encoder(pixels)))
        state = embedding.new_zeros(embedding.shape)
        step_logits = []
        for _ in range(self.max_steps):
            state = self.recurrent(embedding, state)
            step_logits.append(self.readout(state).squeeze(-1))
        return torch.stack(step_logits, dim=1)


class ActiveVisualSearch(nn.Module):
    """Blurred preview plus discrete 4×4 close-up looks; yes/no loss only."""

    def __init__(
        self,
        hidden_size=64,
        max_steps=12,
        grid_size=GRID_SIZE,
        gumbel_temperature=1.0,
        preview_size=16,
    ):
        super().__init__()
        if hidden_size < 1 or max_steps < 1:
            raise ValueError("hidden_size and max_steps must be positive")
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        if gumbel_temperature <= 0:
            raise ValueError("gumbel_temperature must be positive")
        if preview_size < 1:
            raise ValueError("preview_size must be positive")
        self.architecture = "active_search"
        self.hidden_size = hidden_size
        self.max_steps = max_steps
        self.grid_size = grid_size
        self.cell_count = grid_size * grid_size
        self.gumbel_temperature = gumbel_temperature
        self.preview_size = preview_size
        self.coarse_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_size, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.crop_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, hidden_size, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.coarse_projection = nn.Linear(hidden_size, hidden_size)
        self.crop_projection = nn.Linear(hidden_size, hidden_size)
        self.recurrent = nn.GRUCell(hidden_size, hidden_size)
        self.location_head = nn.Linear(hidden_size, self.cell_count)
        self.presence_head = nn.Linear(hidden_size, 1)

    def _select_cells(self, location_logits):
        if self.training:
            weights = F.gumbel_softmax(
                location_logits,
                tau=self.gumbel_temperature,
                hard=True,
                dim=-1,
            )
        else:
            cell_indices = location_logits.argmax(dim=-1)
            weights = F.one_hot(cell_indices, self.cell_count).to(
                dtype=location_logits.dtype
            )
        cell_indices = weights.argmax(dim=-1)
        return weights, cell_indices

    def embed_crops(self, crops):
        """Encode sharp crops shaped [batch, cells, channels, height, width]."""
        batch, cell_count = crops.shape[:2]
        flat_crops = crops.reshape(batch * cell_count, *crops.shape[2:])
        return torch.relu(
            self.crop_projection(self.crop_encoder(flat_crops))
        ).reshape(batch, cell_count, self.hidden_size)

    def initial_state(self, pixels):
        preview = make_coarse_preview(pixels, self.preview_size)
        return torch.tanh(self.coarse_projection(self.coarse_encoder(preview)))

    def forward_with_cells(self, pixels, cells):
        """Run the recurrent path on an explicit look sequence [batch, steps]."""
        if cells.ndim != 2:
            raise ValueError("cells must have shape [batch, steps]")
        batch = pixels.shape[0]
        if cells.shape[0] != batch:
            raise ValueError("cells batch size must match pixels")
        crop_features = self.embed_crops(extract_grid_crops(pixels, self.grid_size))
        state = self.initial_state(pixels)
        step_logits = []
        for step in range(cells.shape[1]):
            cell_indices = cells[:, step]
            if torch.any((cell_indices < 0) | (cell_indices >= self.cell_count)):
                raise ValueError("cell indices must lie inside the grid")
            gather_index = cell_indices[:, None, None].expand(
                batch, 1, self.hidden_size
            )
            crop_embed = torch.gather(crop_features, 1, gather_index).squeeze(1)
            state = self.recurrent(crop_embed, state)
            step_logits.append(self.presence_head(state).squeeze(-1))
        return torch.stack(step_logits, dim=1), cells

    def forward(self, pixels):
        batch = pixels.shape[0]
        # Close-ups stay sharp; only the whole-board preview is degraded.
        crop_features = self.embed_crops(extract_grid_crops(pixels, self.grid_size))
        state = self.initial_state(pixels)
        step_logits = []
        look_cells = []
        location_steps = []
        for _ in range(self.max_steps):
            location_logits = self.location_head(state)
            weights, cell_indices = self._select_cells(location_logits)
            crop_embed = torch.bmm(weights.unsqueeze(1), crop_features).squeeze(1)
            state = self.recurrent(crop_embed, state)
            step_logits.append(self.presence_head(state).squeeze(-1))
            look_cells.append(cell_indices)
            location_steps.append(location_logits)
        return (
            torch.stack(step_logits, dim=1),
            torch.stack(look_cells, dim=1),
            torch.stack(location_steps, dim=1),
        )


def build_model(model_config):
    architecture = model_config.get("architecture", "recurrent")
    hidden_size = model_config["hidden_size"]
    max_steps = model_config["max_steps"]
    if architecture == "recurrent":
        return RecurrentVisualSearch(hidden_size=hidden_size, max_steps=max_steps)
    if architecture == "active_search":
        return ActiveVisualSearch(
            hidden_size=hidden_size,
            max_steps=max_steps,
            grid_size=model_config.get("grid_size", GRID_SIZE),
            gumbel_temperature=model_config.get("gumbel_temperature", 2.0),
            preview_size=model_config.get("preview_size", 16),
        )
    raise ValueError(f"Unknown model architecture: {architecture}")


def load_trained_model(checkpoint_path):
    """Load a trained recurrent or active-search checkpoint for evaluation."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture", "recurrent")
    model_config = {
        "architecture": architecture,
        "hidden_size": checkpoint["hidden_size"],
        "max_steps": checkpoint["max_steps"],
    }
    if architecture == "active_search":
        model_config["grid_size"] = checkpoint.get("grid_size", 4)
        model_config["gumbel_temperature"] = checkpoint.get(
            "gumbel_temperature", 2.0
        )
        model_config["preview_size"] = checkpoint.get("preview_size", 16)
        model = build_model(model_config)
    else:
        model = RecurrentVisualSearch(
            hidden_size=checkpoint["hidden_size"],
            max_steps=checkpoint["max_steps"],
        )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, float(checkpoint["threshold"]), architecture
