'''
Wave-token attention, milestone 1: untrained large-time-step HLLC (euler1d/neural/waves.py) vs first-order HLLC
with substeps (CFL 0.5 each), on held-out random Riemann problems and a strong-shock suite.

python lts_check.py [--cfls 0.5,1,2,4] [--n 100] [--nx 200] [--speeds davis,einfeldt] [--dt_mode per_sample]
                    [--model runs/wave_c4/model_final.pt]   (only at the CFL the model was trained for)
'''
import argparse
import math
import os
import time
import numpy as np
import torch

from euler1d.neural import waves as wv
from euler1d.neural.baseline import first_order
from euler1d.neural.evaluate import n_sub, summarize
from euler1d.neural.wave_attn import WaveAttn
from infrastructure.exact import ExactRiemannSolver
from infrastructure.multi_ref import multi_set
from infrastructure.nfv_dataset import make_set, from_states, save_set, load_set

DX = 1e-3
# (left, right) primitive (rho, u, p), SI, interface at the centre
STRONG = {'sod': ((1.0, 0.0, 1e5), (0.125, 0.0, 1e4)),
          'p1e3': ((1.0, 0.0, 1e5), (1.0, 0.0, 1e2)),
          'p1e5': ((1.0, 0.0, 1e7), (1.0, 0.0, 1e2)),
          'leblanc': ((1.0, 0.0, 1e9), (1e-3, 0.0, 1.0)),
          'collide': ((1.0, 3000.0, 1e5), (1.0, -3000.0, 1e5)),
          'contact': ((1.0, 7000.0, 1e5), (0.125, 7000.0, 1e5)),
          'expand': ((1.0, -1000.0, 1e5), (1.0, 1000.0, 1e5)),
          'nearvac': ((1.0, -1500.0, 1e5), (1.0, 1500.0, 1e5))}


def ghosts(C):
    # wave speed estimates can exceed the exact smax; learned speeds reach e^0.5 x the classical ones
    return max(2 * math.ceil(C) + 2, 3 * math.ceil(C))


def test_set(C, n, nx, dt_mode, ddir):
    G, nt = ghosts(C), round(200 / C)  # same physical time as 400 steps at CFL 0.5
    path = os.path.join(ddir, f'test_nx{nx}_nt{nt}_cfl{C:g}_{dt_mode}_g{G}_n{n}.npz')
    if os.path.exists(path):
        return load_set(path)
    os.makedirs(ddir, exist_ok=True)
    d = make_set(n, nx, nt, DX, 'test', 0, C, G=G, dtype=np.float64, dt_mode=dt_mode)
    save_set(path, d)
    return d


def bad(P, gamma=1.4):
    r = P[:, :, 0]
    p = (gamma - 1) * (P[:, :, 2] - 0.5 * P[:, :, 1]**2 / r)
    return ~torch.isfinite(P).all(-1).all(-1).all(-1) | (r <= 0).any(-1).any(-1) | (p <= 0).any(-1).any(-1)


def multi_data(n, nx, ddir):
    '''4-discontinuity problems, fine-grid HLLC-WENO5Z reference at CFL 0.5 (of the initial smax), 200 steps'''
    path = os.path.join(ddir, f'multi_nx{nx}_nt200_n{n}.npz')
    if os.path.exists(path):
        return load_set(path)
    os.makedirs(ddir, exist_ok=True)
    d = multi_set(n, nx, 200, DX, cfl=0.5, G=10)
    save_set(path, d)
    return d


def roll(Q, G, dt, sch):
    '''sch = (speeds, net) -> prediction, max |nu|, fraction of sample-steps that needed classical substeps'''
    wv.STATS.update(steps=0, sub=0)
    with torch.no_grad():
        P, mx = wv.rollout(Q, G, dt, DX, speeds=sch[0], net=sch[1])
    return P, mx, wv.STATS['sub'] / max(1, wv.STATS['steps'])


def random_suite(C, d, speeds, title=None):
    G, Qn, dtn = int(d['G']), d['Q'], d['dt']
    if title:  # multi set: subsample the CFL 0.5 reference in time
        s = round(C / 0.5)
        Qn, dtn = Qn[:, ::s], dtn * s
    nt = Qn.shape[1] - 1
    Q, dt = torch.as_tensor(Qn), torch.as_tensor(dtn)
    ref = Q[..., G:Q.shape[-1] - G]
    Pb = torch.as_tensor(first_order(Qn, G, dtn, DX, 1.4, n_sub(C)))
    rows = {'HLLC-1 x' + str(n_sub(C)): (Pb, 0.0, 0.0)}
    for k, sch in speeds.items():
        rows[k] = roll(Q, G, dt, sch)
    sb = summarize(Pb, ref, 1, nt // 4)
    print(f'\nCFL {C:g}: {Q.shape[0]} {title or "test"} problems, nx {Q.shape[-1] - 2 * G}, {nt} steps, '
          f'{d.get("dt_mode", "initial smax")} dt, G {G}')
    print(f'  {"scheme":16s} {"ratio":>8s} {"med":>6s} {"win":>5s} {"ratio_h":>8s} {"bad":>4s} {"max nu":>7s} {"sub":>6s}')
    for k, (P, mx, fs) in rows.items():
        s = summarize(P, ref, 1, nt // 4)
        pr = sb['l2'] / s['l2']
        print(f'  {k:16s} {sb["l2"].mean() / s["l2"].mean():8.3f} {pr.median():6.3f} {(s["l2"] < sb["l2"] * (1 - 1e-9)).double().mean():5.2f}'
              f' {sb["l2h"].mean() / s["l2h"].mean():8.3f} {int(bad(P).sum()):4d} {mx:7.2f} {fs:6.3f}'
              + ('  (waves may leave the ghost region)' if mx > G - 1 else ''))


def strong_suite(C, nx, speeds):
    G = ghosts(C)
    print(f'\nStrong suite, CFL {C:g}: relative L1 density error at the final time (neg = rho or p <= 0 at some step)')
    for name, (pl, pr) in STRONG.items():
        sm = ExactRiemannSolver(pl, pr, 0.5 * nx * DX, 1.4).smax()
        T = 50 * DX / sm  # 100 steps at CFL 0.5
        nt = math.ceil(T / (C * DX / sm) - 1e-9)
        d = from_states(pl, pr, 0.5, nx, nt, DX, C, G=G, dtype=np.float64, dt=T / nt)
        Q, ref = torch.as_tensor(d['Q']), torch.as_tensor(d['Q'][:, -1, 0, G:G + nx])
        rows = {'HLLC-1': torch.as_tensor(first_order(d['Q'], G, d['dt'], DX, 1.4, n_sub(C)))}
        sub = {}
        for k, sch in speeds.items():
            rows[k], _, sub[k] = roll(Q, G, torch.as_tensor(d['dt']), sch)
        out = []
        for k, P in rows.items():
            e = ((P[:, -1, 0] - ref).abs().sum() / ref.abs().sum()).item()
            out.append(f'{k} ' + ('neg' if bad(P).any() else f'{e:.2e}' if math.isfinite(e) else 'inf')
                       + (f' (sub {sub[k]:.2f})' if sub.get(k) else ''))
        print(f'  {name:8s} smax {sm:7.0f}  ' + '   '.join(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfls', default='0.5,1,2,4')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--nx', type=int, default=200)
    ap.add_argument('--speeds', default='davis,einfeldt')
    ap.add_argument('--dt_mode', default='per_sample', choices=['per_sample', 'global'])
    ap.add_argument('--data_dir', default='generated_lts')
    ap.add_argument('--skip', default='', help='random,strong,multi')
    ap.add_argument('--model', default='', help='WaveAttn checkpoint(s), comma separated')
    a = ap.parse_args(argv)
    sp = {'LTS ' + s: (s, None) for s in a.speeds.split(',') if s}
    for i, path in enumerate(p for p in a.model.split(',') if p):
        m = WaveAttn.load(path)[0].eval()
        sp[f'WaveAttn{i}'] = (m.speeds, m)
        print(f'WaveAttn{i}: {path}')
    for C in (float(c) for c in a.cfls.split(',')):
        t0 = time.time()
        if 'random' not in a.skip:
            random_suite(C, test_set(C, a.n, a.nx, a.dt_mode, a.data_dir), sp)
        if 'strong' not in a.skip:
            strong_suite(C, a.nx, sp)
        if 'multi' not in a.skip:
            random_suite(C, multi_data(a.n, a.nx, a.data_dir), sp, 'multi-discontinuity')
        print(f'  ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
