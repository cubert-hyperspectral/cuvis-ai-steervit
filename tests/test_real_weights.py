"""Real-weights parity (slow): the node, built from the original checkpoint in THIS environment,
reproduces the golden reference computed with the same weights in the validated reference
environment (steervit 0.2.0 install, transformers 4.x, CPU). Guards the preprocessing, the
prompt batching and the transformers-major compatibility at once. The golden reference predates
the commercial default (0.5.0), so the node names the original checkpoint explicitly.

Run with ``pytest -m slow``; the checkpoint, the timm DINOv2 trunk and RoBERTa-large come from
cuvis-ai-core's model-weight registry (the ``cubert-gmbh`` mirrors): provisioned in the model cache
(``download-model download steervit_dinov2_base vit_base_patch14_dinov2_lvd142m roberta_large``) or
fetched from the hub when online.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cuvis_ai_steervit.node.steervit import (
    ORIGINAL_CHECKPOINT,
    UPSTREAM_HF_REPO,
    UPSTREAM_HF_REVISION,
    SteerViTExtractor,
)

pytestmark = pytest.mark.slow

GOLDEN = Path(__file__).resolve().parent / "data" / "steervit_golden.pt"


@pytest.fixture(scope="module")
def golden() -> dict:
    if not GOLDEN.exists():
        pytest.skip("golden reference not present")
    return torch.load(GOLDEN, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def node(golden) -> SteerViTExtractor:
    try:
        return SteerViTExtractor(
            checkpoint=ORIGINAL_CHECKPOINT,
            hf_repo=UPSTREAM_HF_REPO,
            hf_revision=UPSTREAM_HF_REVISION,
            prompts=golden["prompts"],
            name="sv",
        ).eval()
    except Exception as exc:  # noqa: BLE001 - offline machines skip rather than fail
        pytest.skip(f"SteerViT weights unavailable: {exc}")


def test_geometry_matches_reference(node, golden):
    assert node._resolution == golden["resolution"]
    assert node.grid_size == golden["grid"]
    assert node._num_prefix == golden["num_prefix_tokens"]
    assert torch.allclose(node._mean.flatten(), torch.tensor(golden["mean"]))
    assert torch.allclose(node._std.flatten(), torch.tensor(golden["std"]))


def test_text_tower_dropped_after_caching(node, golden):
    assert not hasattr(node._model, "text_model")
    assert (
        node._prompt_feats.shape[0] == len(golden["prompts"])
        and node._prompt_feats.shape[-1] == 768
    )
    assert not any("text_model" in k for k in node.state_dict())


def test_prompted_map_and_features_match_reference(node, golden):
    """The cached-prompt path reproduces the ORIGINAL text-conditioned forward's numbers."""
    img = golden["image"]
    with torch.no_grad():
        patch, logits = node._run(node._preprocess(img), node._prompt_feats, node._prompt_mask)
    grid = torch.sigmoid(logits).reshape(1, len(node.prompts), node.grid_size, node.grid_size)
    assert torch.allclose(grid[0], golden["scores_grid_per_prompt"], atol=2e-3), (
        (grid[0] - golden["scores_grid_per_prompt"]).abs().max()
    )
    f0 = patch[0, 0]  # prompt-0 tokens [G*G, D]
    assert torch.allclose(f0[:16], golden["features_prompt0_first16"], atol=5e-3, rtol=1e-3)
    assert torch.allclose(f0.norm(dim=1), golden["features_prompt0_token_norms"], rtol=1e-3)
    assert torch.allclose(f0.mean(0), golden["features_prompt0_mean"], atol=5e-3)

    out = node(rgb_image=img)
    assert out["features"].shape == (1, node.grid_size, node.grid_size, f0.shape[1])
    assert torch.allclose(out["features"][0].reshape(-1, f0.shape[1]), f0, atol=1e-5)
    assert out["scores"].shape == (1, img.shape[1], img.shape[2], 1)


def test_the_commercial_default_loads_every_checkpoint_tensor():
    """The default node is built from the commercial base checkpoint. Every tensor of the file
    reaches the model (the loader uses ``strict=False``, so a renamed key would be dropped without
    an error), and a forward gives finite outputs of the documented shapes."""
    from cuvis_ai_core.data.model_weights import ModelWeights, ModelWeightsMissingError

    from cuvis_ai_steervit.weights import STEERVIT_COMMERCIAL_BASE

    try:
        node = SteerViTExtractor(name="sv").eval()
        path = ModelWeights.resolve(STEERVIT_COMMERCIAL_BASE)
    except ModelWeightsMissingError as exc:
        pytest.skip(f"commercial SteerViT weights not provisioned: {exc}")
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    model_state = node._model.state_dict()
    assert set(state) <= set(model_state), sorted(set(state) - set(model_state))
    for key, value in state.items():
        assert torch.equal(model_state[key], value), key

    image = torch.rand(1, 120, 160, 3, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        out = node.forward(rgb_image=image)
    grid = node.grid_size
    assert out["features"].shape == (1, grid, grid, 768)
    assert out["scores"].shape == (1, 120, 160, 1)
    assert out["anomaly_score"].shape == (1,)
    assert all(torch.isfinite(value).all() for value in out.values())
