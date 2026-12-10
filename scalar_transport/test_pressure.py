import numpy as np
import torch

from scalar_transport import pressure as pr, run as st


def test_exact_and_lts():
    a, b, xf = pr.ics(3, np.random.default_rng(0))
    R = pr.exact(a, b, xf, 40, 2)
    assert np.allclose(R.sum(-1), R[:, :1].sum(-1))
    wp, wm = pr.split(R)  # two steps = 7 cells, so the exact solution is a shift
    assert np.allclose(wp[:, 2], np.roll(wp[:, 0], 7, -1))
    assert np.allclose(wm[:, 2], np.roll(wm[:, 0], -7, -1))
    # before the waves of the two jumps meet, the middle state is the acoustic Riemann solution
    R = pr.exact(a, b, np.full(3, 0.5), 40, 1)
    ps = (a[:, 0] + b[:, 0]) / 2 + (a[:, 1] - b[:, 1]) / 2
    assert np.allclose(R[:, 1, 0, 20], ps)
    # lts_weights are the flux of the lts step
    u, w = R[:, 1], pr.lts_weights()
    F = np.stack([sum(w[j + 7] * np.roll(u[:, 1 - c], -j, -1) + np.sign(0.5 - j) * w[j + 7] * np.roll(u[:, c], -j, -1)
                      for j in range(-7, 9)) for c in (0, 1)], 1)
    step = pr.classical(lambda q: st.apply_kernel(q, st.kernel('adv', 5)))
    assert np.allclose(step(u), u - pr.C * (F - np.roll(F, 1, -1)))


def test_models():
    for cls in pr.ARCH.values():
        m = cls(5, 0.0, 1.0).double()
        u = torch.randn(3, 2, 40, dtype=torch.float64)
        assert torch.allclose(m(u), u)  # zero init
        with torch.no_grad():
            for q in m.parameters():
                q.add_(0.1 * torch.randn_like(q))
        v, F = m(u), m.flux(u)
        assert torch.allclose(v.sum(-1), u.sum(-1))
        assert torch.allclose(v, u - pr.C * (F - torch.roll(F, 1, -1)))
