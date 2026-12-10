'''
Wave-token attention, milestone 1: untrained large-time-step HLLC (euler1d/neural/waves.py) vs first-order HLLC
with substeps (CFL 0.5 each), on held-out random Riemann problems and a strong-shock suite.

python lts_check.py [--cfls 0.5,1,2,4] [--n 100] [--nx 200] [--speeds davis,einfeldt] [--dt_mode per_sample]
                    [--model runs/wave_c4/model_final.pt]   (only at the CFL the model was trained for)
--model takes WaveAttn, ReconModel and train_wave --arch trans / attn checkpoints, comma separated.
'''
import argparse
import math
import os
import time
import numpy as np
import torch

from euler1d.neural import pair_norm, waves as wv
from euler1d.neural.baseline import first_order
from euler1d.neural.evaluate import n_sub, summarize
from euler1d.neural import recon as rc
from euler1d.neural.pairwise import PairModel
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


def ghosts(C, sp={}):
    # wave speed estimates can exceed the exact smax; learned speeds reach e^0.5 x the classical ones
    return max(2 * math.ceil(C) + 2, 3 * math.ceil(C), *(s.g for s in sp.values() if isinstance(s, PairModel)))


def test_set(C, n, nx, dt_mode, ddir, sp={}):
    G, nt = ghosts(C, sp), round(200 / C)  # same physical time as 400 steps at CFL 0.5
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
    '''sch = (speeds, net, recon) or a PairModel -> prediction, max |nu|, fraction of sample-steps that needed classical substeps'''
    if isinstance(sch, PairModel):
        with torch.no_grad():
            return pair_norm.rollout(sch, Q, G, dt, DX), 0.0, 0.0
    wv.STATS.update(steps=0, sub=0, first=0)
    with torch.no_grad():
        P, mx = wv.rollout(Q, G, dt, DX, speeds=sch[0], net=sch[1], recon=sch[2], bands=sch[3] if len(sch) > 3 else None)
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


def plot_strong(res, C, stem):
    '''res[name] = (exact Q (3, nx), {scheme: Q (3, nx)}); writes <stem>_cfl<C>_rho.png and _p.png'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prim_np = lambda Q: (Q[0], 0.4 * (Q[2] - 0.5 * Q[1]**2 / Q[0]))
    for j, lab in ((0, 'rho'), (1, 'p')):
        fig, axs = plt.subplots(2, 4, figsize=(18, 7.5))
        for ax, (name, (ex, sch)) in zip(axs.flat, res.items()):
            x = (np.arange(ex.shape[-1]) + 0.5) * DX
            e = prim_np(ex)[j]
            ax.plot(x, e, 'k-', lw=2.2, alpha=0.35, label='exact')
            for i, (k, Q) in enumerate(sch.items()):
                hl = k.startswith('HLLC')
                ax.plot(x, prim_np(Q)[j], '--' if hl else '-', lw=1, color='0.45' if hl else f'C{i}', label=k)
            if e.max() > 50 * max(e.min(), 1e-300):
                ax.set_yscale('log')
            m, M = e.min(), e.max()  # a blown-up scheme must not hide the others
            lo, hi = ax.get_ylim()
            if ax.get_yscale() == 'log':
                ax.set_ylim(max(lo, m / 30), min(hi, 30 * M))
            else:
                w = max(M - m, 0.1 * M)
                ax.set_ylim(max(lo, m - w), min(hi, M + w))
            ax.set_title(name, fontsize=10)
            ax.tick_params(labelsize=8)
        axs.flat[0].legend(fontsize=7)
        fig.suptitle(f'Strong suite, CFL {C:g}, final time: {"density" if j == 0 else "pressure"}')
        fig.tight_layout()
        fig.savefig(f'{stem}_cfl{C:g}_{lab}.png', dpi=110)
        plt.close(fig)


def strong_suite(C, nx, speeds, plot=''):
    G = ghosts(C, speeds)
    res, err = {}, {}
    print(f'\nStrong suite, CFL {C:g}: relative L1 density error at the final time (neg = rho or p <= 0 at some step)')
    for name, (pl, pr) in STRONG.items():
        sm = ExactRiemannSolver(pl, pr, 0.5 * nx * DX, 1.4).smax()
        T = 50 * DX / sm  # 100 steps at CFL 0.5
        nt = math.ceil(T / (C * DX / sm) - 1e-9)
        d = from_states(pl, pr, 0.5, nx, nt, DX, C, G=G, dtype=np.float64, dt=T / nt)
        Q, ref = torch.as_tensor(d['Q']), torch.as_tensor(d['Q'][:, -1, 0, G:G + nx])
        rows = {'HLLC-1': torch.as_tensor(first_order(d['Q'], G, d['dt'], DX, 1.4, n_sub(C)))}
        sub, first = {}, {}
        for k, sch in speeds.items():
            rows[k], _, sub[k] = roll(Q, G, torch.as_tensor(d['dt']), sch)
            first[k] = wv.STATS['first'] / max(1, wv.STATS['steps'])
        out = []
        for k, P in rows.items():
            e = ((P[:, -1, 0] - ref).abs().sum() / ref.abs().sum()).item()
            err.setdefault(name, {})[k] = e if not bad(P).any() else float('inf')
            out.append(f'{k} ' + (f'{e:.2e}' if math.isfinite(e) else 'inf') + (' neg' if bad(P).any() else '')
                       + (f' (sub {sub[k]:.2f})' if sub.get(k) else '') + (f' (1st {first[k]:.2f})' if first.get(k) else ''))
        print(f'  {name:8s} smax {sm:7.0f}  ' + '   '.join(out))
        res[name] = (d['Q'][0, -1, :, G:G + nx], {k: P[0, -1].numpy() for k, P in rows.items()})
    if plot:
        plot_strong(res, C, plot)
    return res, err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfls', default='0.5,1,2,4')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--nx', type=int, default=200)
    ap.add_argument('--speeds', default='davis,einfeldt')
    ap.add_argument('--dt_mode', default='per_sample', choices=['per_sample', 'global'])
    ap.add_argument('--data_dir', default='generated_lts')
    ap.add_argument('--skip', default='', help='random,strong,multi')
    ap.add_argument('--limiters', default='', help='classical second-order LTS rows (einfeldt): minmod,mc,superbee')
    ap.add_argument('--bands', default='', help='exact core + second-order bands (waves.band_deposit): minmod,mc,superbee,thetas')
    ap.add_argument('--model', default='', help='WaveAttn / ReconModel checkpoint(s), comma separated')
    ap.add_argument('--plot', default='', help='strong-suite plots: <plot>_cfl<C>_rho.png, _p.png')
    a = ap.parse_args(argv)
    sp = {'LTS ' + s: (s, None, None) for s in a.speeds.split(',') if s}
    for k in (k for k in a.limiters.split(',') if k):
        sp['LTS2 ' + k] = ('einfeldt', None, rc.fixed(rc.NAMES.index(k)))
    for k in (k for k in a.bands.split(',') if k):
        sp['band ' + k] = ('exact', None, None, k)
    for i, path in enumerate(p for p in a.model.split(',') if p):
        m = pair_norm.load(path)
        if m is not None:
            sp[f'{"attn" if m.mode == "attn" else "trans"}{i}'] = m
        else:
            m, net, rec, speeds = rc.load(path)
            b = m if m.kind == 'band' else getattr(m, 'bands', None)
            sp[f'model{i}'] = (speeds, net, rec) + ((b,) if b is not None else ())
        print(f'model{i} ({m.kind}): {path}')
    for C in (float(c) for c in a.cfls.split(',')):
        t0 = time.time()
        if 'random' not in a.skip:
            random_suite(C, test_set(C, a.n, a.nx, a.dt_mode, a.data_dir, sp), sp)
        if 'strong' not in a.skip:
            strong_suite(C, a.nx, sp, a.plot)
        if 'multi' not in a.skip:
            random_suite(C, multi_data(a.n, a.nx, a.data_dir),
                         {k: s for k, s in sp.items() if not isinstance(s, PairModel)}, 'multi-discontinuity')
        print(f'  ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
