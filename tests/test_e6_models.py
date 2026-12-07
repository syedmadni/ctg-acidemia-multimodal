"""Unit tests for the E6 architectures (src/shortcut/models_e6.py). Synthetic data, no CTU-UHB needed."""
import torch

from src.models.ctg_cnn import CTGOnlyModel
from src.shortcut.models_e6 import (BiGRUNet, TransformerPE, front_end, original_middle_pool, parameter_counts)
from src.shortcut.run_shortcut import ENCODER
from src.utils.seed import set_global_seed


def _x(B=3, T=5400, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, 2, generator=g)


def _models(seed=0):
    torch.manual_seed(seed)
    return CTGOnlyModel(input_channels=2, **ENCODER).eval(), TransformerPE(**ENCODER).eval(), BiGRUNet(**ENCODER).eval()


def test_output_shapes():
    _, a1, a2 = _models()
    x = _x()
    with torch.no_grad():
        assert a1(x).shape == (3,)
        assert a2(x).shape == (3,)
        h = front_end(a1, x)
    assert h.shape == (3, 1350, 64)
    assert a1.pe.shape == (1350, 64)


def test_a1_order_sensitive_original_not():
    orig, a1, _ = _models()
    a1.load_state_dict(orig.state_dict())           # same weights: only the positional encoding differs
    x = _x(B=2, seed=1)
    perm = torch.randperm(1350, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        h = front_end(orig, x)
        o, o_p = original_middle_pool(orig, h), original_middle_pool(orig, h[:, perm])
        a, a_p = a1.middle_pool(h), a1.middle_pool(h[:, perm])
    assert torch.allclose(o, o_p, atol=1e-5)        # original: permutation invariant
    assert not torch.allclose(a, a_p, atol=1e-3)    # A1: permutation changes the output
    a1.pe.zero_()                                   # without the encoding, A1 is the original network
    with torch.no_grad():
        assert torch.allclose(a1(x), orig(x), atol=1e-6)


def test_a2_order_sensitive():
    _, _, a2 = _models()
    x = _x(B=2, seed=2)
    with torch.no_grad():
        assert not torch.allclose(a2(x), a2(torch.flip(x, dims=[1])), atol=1e-4)


def test_parameter_counts_positive_integers():
    pc = parameter_counts()
    assert set(pc) == {"original", "A1", "A2"}
    assert all(isinstance(v, int) and v > 0 for v in pc.values())
    assert pc["A1"] == pc["original"]               # fixed positional encoding adds no trainable parameters


def test_reproducible_initialisation():
    for cls in (TransformerPE, BiGRUNet):
        set_global_seed(123)
        m1 = cls(**ENCODER)
        set_global_seed(123)
        m2 = cls(**ENCODER)
        s1, s2 = m1.state_dict(), m2.state_dict()
        assert s1.keys() == s2.keys()
        assert all(torch.equal(s1[k], s2[k]) for k in s1)
