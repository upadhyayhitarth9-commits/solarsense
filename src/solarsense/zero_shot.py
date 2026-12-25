"""CLIP zero-shot baseline (SS-09): classify panels from text descriptions, with no training.

CLIP (Radford et al., 2021) was trained on 400M image-caption pairs to place an image
and a sentence that describes it close together in one embedding space. To classify,
we embed one or more sentences per class, embed the photo, and pick the class whose
sentences are most similar (cosine similarity).

This answers: how much does training on our own images add over a general-purpose
model that has never seen this dataset? Prompts are chosen on validation; the test set
is used once, for the chosen prompts (ADR 0003).
"""

from __future__ import annotations

import numpy as np
import torch

from .dataset_index import CLASSES

CLIP_MODEL = "openai/clip-vit-base-patch32"

# Candidate prompt sets, compared on validation. Several sentences per class are
# averaged ("prompt ensembling", from the CLIP paper): it smooths out the wording of
# any single sentence.
PROMPT_SETS: dict[str, dict[str, list[str]]] = {
    # The class name in the standard CLIP template.
    "class_name": {
        "Clean": ["a photo of a clean solar panel."],
        "Dusty": ["a photo of a dusty solar panel."],
        "Bird-drop": ["a photo of a bird-drop solar panel."],
        "Snow-covered": ["a photo of a snow-covered solar panel."],
        "Electrical-damage": ["a photo of an electrical-damage solar panel."],
        "Physical-damage": ["a photo of a physical-damage solar panel."],
    },
    # One sentence per class that describes what the condition looks like.
    "descriptive": {
        "Clean": ["a photo of a clean, shiny solar panel."],
        "Dusty": ["a photo of a solar panel covered in dust and dirt."],
        "Bird-drop": ["a photo of a solar panel with bird droppings on it."],
        "Snow-covered": ["a photo of a solar panel covered in snow."],
        "Electrical-damage": ["a photo of a solar cell with brown burn marks."],
        "Physical-damage": ["a photo of a solar panel with cracked, shattered glass."],
    },
    # Several descriptions per class, averaged.
    "ensemble": {
        "Clean": [
            "a photo of a clean solar panel.",
            "a photo of a clean, shiny solar panel.",
            "a photo of a spotless blue solar panel on a roof.",
        ],
        "Dusty": [
            "a photo of a dusty solar panel.",
            "a photo of a solar panel covered in dust and dirt.",
            "a photo of a dirty, grey solar panel.",
        ],
        "Bird-drop": [
            "a photo of a solar panel with bird droppings.",
            "a photo of bird poop on a solar panel.",
            "a photo of a solar panel stained with bird droppings.",
        ],
        "Snow-covered": [
            "a photo of a solar panel covered in snow.",
            "a photo of snow on a solar panel.",
            "a photo of a snowy solar panel in winter.",
        ],
        "Electrical-damage": [
            "a photo of an electrically damaged solar panel.",
            "a photo of a solar cell with brown burn marks.",
            "a photo of a burnt hot spot on a solar cell.",
        ],
        "Physical-damage": [
            "a photo of a physically damaged solar panel.",
            "a photo of a solar panel with cracked, shattered glass.",
            "a photo of a broken solar panel with an impact crack.",
        ],
    },
}


def load_clip(device=None):
    """Load CLIP and its processor (downloaded once to the Hugging Face cache, ~600 MB)."""
    from transformers import CLIPModel, CLIPProcessor  # imported here: only this module needs it

    from .utils import get_device

    device = device or get_device()
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    return model, CLIPProcessor.from_pretrained(CLIP_MODEL)


def _normalise(x: torch.Tensor) -> torch.Tensor:
    """Unit length, so a dot product between two embeddings is their cosine similarity."""
    return x / x.norm(dim=-1, keepdim=True)


@torch.no_grad()
def encode_images(model, processor, images: list, batch_size: int = 32) -> torch.Tensor:
    """Unit-length CLIP embeddings for a list of PIL images, shape (N, D).

    The processor applies CLIP's own preprocessing (resize, centre crop to 224,
    CLIP normalisation): the one CLIP was trained with, not ours.
    """
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(images), batch_size):
        pixels = processor(images=images[start : start + batch_size], return_tensors="pt")["pixel_values"]
        out.append(_normalise(model.get_image_features(pixel_values=pixels.to(device)).pooler_output).cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_classes(model, processor, prompts: dict[str, list[str]]) -> torch.Tensor:
    """One unit-length embedding per class, in CLASSES order, shape (num_classes, D).

    Each class's sentences are embedded, averaged, and normalised again.
    """
    device = next(model.parameters()).device
    rows = []
    for cls in CLASSES:
        tokens = processor(text=prompts[cls], return_tensors="pt", padding=True)
        emb = model.get_text_features(
            input_ids=tokens["input_ids"].to(device), attention_mask=tokens["attention_mask"].to(device)
        ).pooler_output
        rows.append(_normalise(_normalise(emb).mean(dim=0)).cpu())
    return torch.stack(rows)


def predict(image_emb: torch.Tensor, class_emb: torch.Tensor) -> np.ndarray:
    """Index of the most similar class for each image (highest cosine similarity)."""
    return (image_emb @ class_emb.T).argmax(dim=1).numpy()
