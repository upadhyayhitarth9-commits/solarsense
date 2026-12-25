"""Tests for the CLIP zero-shot baseline (SS-09). A tiny fake CLIP stands in for the
real one, so the tests never download the 600 MB model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from solarsense.dataset_index import CLASSES  # noqa: E402
from solarsense.zero_shot import PROMPT_SETS, encode_classes, encode_images, predict  # noqa: E402

DIM = 16  # more axes than token ids used in the tests, so classes never overlap


class FakeProcessor:
    """Turns each text into a token id and each image into a small tensor."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text=None, images=None, return_tensors="pt", padding=False):
        if text is not None:
            ids = torch.tensor([[self.vocab.setdefault(t, len(self.vocab))] for t in text])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        return {"pixel_values": torch.stack([torch.full((3, 2, 2), float(v)) for v in images])}


class FakeClip(torch.nn.Module):
    """Text id k -> a vector pointing mostly along axis k % DIM; image value v -> along axis v."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))  # gives the model a device

    def get_text_features(self, input_ids, attention_mask):
        emb = torch.full((len(input_ids), DIM), 0.1)
        emb[torch.arange(len(input_ids)), input_ids[:, 0] % DIM] = 3.0
        return SimpleNamespace(pooler_output=emb)

    def get_image_features(self, pixel_values):
        emb = torch.full((len(pixel_values), DIM), 0.1)
        emb[torch.arange(len(pixel_values)), pixel_values[:, 0, 0, 0].long()] = 2.0
        return SimpleNamespace(pooler_output=emb)


@pytest.mark.parametrize("name", sorted(PROMPT_SETS))
def test_every_prompt_set_covers_every_class(name):
    prompts = PROMPT_SETS[name]
    assert set(prompts) == set(CLASSES)
    assert all(prompts[c] and all(isinstance(s, str) and s for s in prompts[c]) for c in CLASSES)


def test_predict_picks_the_most_similar_class():
    class_emb = torch.eye(3)
    image_emb = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.0, 0.2, 0.7]])
    assert predict(image_emb, class_emb).tolist() == [1, 0, 2]


def test_class_embeddings_are_unit_length_and_in_class_order():
    prompts = {c: [f"{c} one", f"{c} two"] for c in CLASSES}
    emb = encode_classes(FakeClip(), FakeProcessor(), prompts)
    assert emb.shape == (len(CLASSES), DIM)
    assert torch.allclose(emb.norm(dim=1), torch.ones(len(CLASSES)))
    # The first class's two sentences got token ids 0 and 1: its average points along axes 0 and 1.
    assert set(emb[0].topk(2).indices.tolist()) == {0, 1}


def test_image_embeddings_are_batched_and_unit_length():
    images = [0, 1, 2, 3, 4]  # the fake processor accepts plain numbers as "images"
    emb = encode_images(FakeClip(), FakeProcessor(), images, batch_size=2)
    assert emb.shape == (5, DIM)
    assert torch.allclose(emb.norm(dim=1), torch.ones(5))
    assert emb.argmax(dim=1).tolist() == images


def test_end_to_end_with_the_fake_model():
    """Image v points along axis v; class k's prompts got ids 2k and 2k+1. So image 2k
    is most similar to class k."""
    prompts = {c: [f"{c} a", f"{c} b"] for c in CLASSES[:4]}
    prompts.update({c: [f"{c} a"] for c in CLASSES[4:]})
    model, proc = FakeClip(), FakeProcessor()
    class_emb = encode_classes(model, proc, prompts)
    image_emb = encode_images(model, proc, [0, 2, 4, 6])
    assert predict(image_emb, class_emb).tolist() == [0, 1, 2, 3]
