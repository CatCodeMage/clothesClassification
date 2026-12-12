"""Data augmentation: random variations of the training images, so every epoch sees slightly different
versions of the same products. It works on batches of uint8 pixels as (image, height, width, channel),
the form image_data keeps them in, so the networks and the feature extraction can share it.

No brightness or contrast changes: they would turn Navy Blue into Blue and make baseColour labels wrong.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from image_data import NO_LABEL

MAX_ROTATION_DEGREES = 10
GRAYSCALE_SHARE = 0.2
# The weights PIL's convert("L") uses (ITU-R 601), so a gray copy looks like the dataset's own grayscale images.
LUMINANCE_WEIGHTS = (0.299, 0.587, 0.114)

def augment_batch(pixels: torch.Tensor, labels: dict[str, torch.Tensor], augmentation: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply one of AUGMENTATIONS to a batch and return the new pixels and labels."""
    if augmentation not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation {augmentation!r}; choose one of {sorted(AUGMENTATIONS)}")
    return AUGMENTATIONS[augmentation](pixels, labels)

def no_augmentation(pixels: torch.Tensor, labels: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return pixels, labels

def geometric(pixels: torch.Tensor, labels: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return turn(mirror(pixels)), labels

def geometric_and_grayscale(pixels: torch.Tensor, labels: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mirror and turn, then turn GRAYSCALE_SHARE of the images gray. Those lose their baseColour label,
    as the images that were already grayscale do, so only the shape heads learn from them."""
    pixels = turn(mirror(pixels))
    is_turned_gray = torch.rand(len(pixels), device=pixels.device) < GRAYSCALE_SHARE
    pixels = torch.where(is_turned_gray.view(-1, 1, 1, 1), to_grayscale(pixels), pixels)
    colour_labels = torch.where(is_turned_gray, NO_LABEL, labels["baseColour"])
    return pixels, {**labels, "baseColour": colour_labels}

def mirror(pixels: torch.Tensor) -> torch.Tensor:
    """Each image is mirrored left to right half of the time."""
    is_mirrored = torch.rand(len(pixels), device=pixels.device) < 0.5
    return torch.where(is_mirrored.view(-1, 1, 1, 1), pixels.flip(dims=[2]), pixels)

def turn(pixels: torch.Tensor) -> torch.Tensor:
    """Each image is turned by a random angle of up to MAX_ROTATION_DEGREES either way."""
    image_count, height, width, _ = pixels.shape
    angles = torch.deg2rad((torch.rand(image_count, device=pixels.device) * 2 - 1) * MAX_ROTATION_DEGREES)
    cosine, sine, zero = torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)
    # affine_grid works in coordinates from -1 to 1 on both axes; the height / width factors keep the
    # turn a true rotation on these 60x80 images instead of a skew.
    rotation = torch.stack([
        torch.stack([cosine, -sine * height / width, zero], dim=1),
        torch.stack([sine * width / height, cosine, zero], dim=1),
    ], dim=1)
    images = pixels.permute(0, 3, 1, 2).float()
    grid = F.affine_grid(rotation, list(images.shape), align_corners=False)
    # The corners uncovered by the turn copy the nearest edge pixel: the white background of the photo.
    turned = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    return turned.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)

def to_grayscale(pixels: torch.Tensor) -> torch.Tensor:
    """The same images in gray, still with three channels so the networks read them as any other."""
    weights = torch.tensor(LUMINANCE_WEIGHTS, device=pixels.device)
    gray = (pixels.float() * weights).sum(dim=3, keepdim=True).round().to(torch.uint8)
    return gray.expand(-1, -1, -1, 3)

AUGMENTATIONS = {"none": no_augmentation, "geometric": geometric, "geometric_and_grayscale": geometric_and_grayscale}