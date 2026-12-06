import json

import numpy as np
import pytest
import torch

import lts_check
import train_wave
from euler1d.neural import pair_norm
from infrastructure.nfv_dataset import from_states


def _model(mode, C=4.0):
    torch.manual_seed(0)
    m = pair_norm.build(C, mode)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return m


def _data(sr=1.0, sv=1.0, C=4.0):
    side = lambda r, u, p: (r * sr, u * sv, p * sr * sv**2)
    d = from_states(side(1.0, 50.0, 1e5), side(0.125, 0.0, 1e4), 0.5, 60, 3, 1e-3, C, G=15, dtype=np.float64)
    return torch.as_tensor(d['Q']), d['dt']


@pytest.mark.parametrize('mode', ['transport', 'attn'])
def test_scale_invariant(mode):
    m = _model(mode)
    Q, dt = _data()
    P = pair_norm.rollout(m, Q, 15, dt, 1e-3)
    Q2, dt2 = _data(7.0, 200.0)
    P2 = pair_norm.rollout(m, Q2, 15, dt2, 1e-3)
    s = torch.tensor([7.0, 1400.0, 7.0 * 200.0**2], dtype=Q.dtype).view(1, 1, 3, 1)
    assert torch.allclose(P2 / s, P, rtol=1e-8)
    assert not torch.allclose(P[:, -1], P[:, 0])
    # the trained step is dt/dx = r0: the parcel part keeps rho >= 0 only if the units agree
    assert (P[:, :, 0] >= 0).all()


@pytest.mark.parametrize('mode', ['transport', 'attn'])
def test_uniform_state_is_kept(mode):
    Q = torch.tensor([2.0, 2.0 * 3e4, 1e10], dtype=torch.float64).view(1, 1, 3, 1).expand(1, 4, 3, 90)
    P = pair_norm.rollout(_model(mode), Q, 15, [1e-8], 1e-3)
    assert torch.allclose(P, Q[..., 15:-15], rtol=1e-10)


def test_suite_samples():
    pl, pr, xf = train_wave.sample_suite(200, np.random.default_rng(0))
    c = [np.sqrt(1.4 * s[:, 2] / s[:, 0]) for s in (pl, pr)]
    assert pl.shape == pr.shape == (200, 3) and len(xf) == 200
    assert (pr[:, 1] - pl[:, 1] < 5 * (c[0] + c[1])).all()
    assert (pl[:, [0, 2]] > 0).all() and (pr[:, [0, 2]] > 0).all()


@pytest.mark.parametrize('arch', ['trans', 'attn'])
def test_train_then_check(tmp_path, arch):
    out = tmp_path / 'r'
    train_wave.main(['--out', str(out), '--arch', arch, '--train_on', 'suite', '--schedule', '4:1e-3:50:2', '--n_train', '8',
                     '--n_eval', '4', '--batch_size', '4', '--eval_every', '2', '--data_dir', str(tmp_path / 'd')])
    r = json.load(open(out / 'result.json'))
    assert r['steps'] == 4 and 'ratio_h' in r['final']['suite']
    lts_check.main(['--cfls', '4', '--n', '2', '--nx', '50', '--speeds', 'einfeldt', '--skip', 'multi', '--data_dir',
                    str(tmp_path / 'l'), '--model', str(out / 'model_final.pt'), '--plot', str(tmp_path / 'p')])
    assert (tmp_path / 'p_cfl4_rho.png').exists() and (tmp_path / 'p_cfl4_p.png').exists()
