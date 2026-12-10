import numpy as np
import torch

from scalar_transport import run as st


def test_exact_and_baselines():
    a, b, xf = np.array([1.0, -2.0]), np.array([3.0, 0.5]), np.array([0.3, 0.71])
    for pde in ('adv', 'diff'):
        R = st.exact(a, b, xf, pde, 40, 4)
        assert np.allclose(R.sum(-1), R[:, :1].sum(-1))  # conservative
    st.STEP['adv'] = 2.0  # integer shift: exact = roll
    try:
        R = st.exact(a, b, xf, 'adv', 40, 3)
        assert np.allclose(R[:, 3], np.roll(R[:, 0], 6, -1))
    finally:
        st.STEP['adv'] = 3.5
    R = st.exact(a, b, xf, 'diff', 40, 10)
    U = st.roll_np(R[:, 0], 10, lambda u: st.sub(u, 'diff'))
    assert np.abs(U[:, -1] - R[:, -1]).max() < 0.05


def test_model_conservative():
    m = st.Transport(5, 0.0, 1.0)
    u = torch.randn(3, 30)
    v = m(u)
    assert torch.allclose(v.sum(-1), u.sum(-1), atol=1e-5)
    assert m.fractions(u)[:, 5].mean() > 0.89


def test_attn_conservative():
    m = st.Attn(5, 0.0, 1.0)
    u = torch.randn(3, 30)
    assert torch.allclose(m(u).sum(-1), u.sum(-1), atol=1e-5)
    assert torch.allclose(m.fractions(u)[:, 5], torch.tensor(0.9), atol=1e-5)  # Wq = 0: rel bias only
