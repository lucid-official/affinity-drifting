"""Conditional flow matching reference (D26): Lucid's OT path, unchanged, and the toy generator wrapper."""

import lucid
import numpy as np
from lucid.models.generative.flow_matching import FlowMatchingConfig, FlowMatchingModel

from affdrift.models.flow import FlowMatchingGenerator, OTPath
from affdrift.models.generator import GeneratorSpec


def test_ot_path_is_lucids_path_bit_for_bit() -> None:
    """``OTPath`` delegates to Lucid: same x_t and target as ``FlowMatchingModel`` on the same numbers (tol 0)."""
    cfg = FlowMatchingConfig(sample_size=8, base_channels=16, channel_mult=(1, 2), num_res_blocks=1,
                             attention_resolutions=(), resnet_groups=8)
    ref = FlowMatchingModel(cfg)
    path = OTPath(sigma_min=cfg.sigma_min)
    rng = np.random.default_rng(0)
    x1, x0 = rng.normal(size=(5, 3, 8, 8)).astype(np.float32), rng.normal(size=(5, 3, 8, 8)).astype(np.float32)
    t = rng.uniform(size=5).astype(np.float32)
    a, b, tt = lucid.tensor(x1), lucid.tensor(x0), lucid.tensor(t)
    tb = lucid.tensor(t.reshape(-1, 1, 1, 1))
    np.testing.assert_array_equal(path.path_sample(a, b, tb).numpy(), ref.path_sample(a, b, tt).numpy())
    np.testing.assert_array_equal(path.conditional_target(a, b, tb).numpy(), ref.conditional_target(a, b, tt).numpy())


def test_flow_generator_shapes_and_zero_field() -> None:
    """``forward(ε, c)`` returns 2-D samples; with a zero velocity field the sample is x0 = ε[..., :2]."""
    gen = FlowMatchingGenerator(GeneratorSpec(eps_dim=4), steps=4, sigma_min=1e-4)
    eps, c = lucid.randn(3, 5, 4), lucid.rand(3, 1, 2)
    assert gen(eps, c).shape == (3, 5, 2)
    for p in gen.field.head.parameters():
        p.data = p.data * 0.0
    np.testing.assert_allclose(gen(eps, c).numpy(), eps.numpy()[..., :2], atol=1e-6)
    loss = gen.loss(lucid.randn(3, 5, 2), eps[..., :2], lucid.rand(3, 5, 1), c)
    assert loss.shape == () and np.isfinite(float(loss.item()))
