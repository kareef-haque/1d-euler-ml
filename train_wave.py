'''
Train WaveAttn (wave-token attention, milestone 2; --arch wave) or ReconModel (learned sub-cell slopes,
milestone 3; --arch recon [--waves 1]) or BandModel (learned limiter on the exact-core LTS bands; --arch band) or the CNN / attention transport scheme (--arch trans / attn, euler1d/neural/pair_norm.py)
at CFL C, per-sample dt, on random Riemann problems:
standard ranges + strong set (nfv_dataset.sample_strong), half each; or --train_on suite:
randomized versions of the 8 strong-suite problems (sample_suite). Loss: MSE over the rollout of the conserved variables scaled per sample by (rho_max, rho_max smax, rho_max smax^2), so strong and standard problems weigh alike.
Eval: ratio = error of the classical LTS scheme / error of the model (> 1: the model helps); recon also against the
classical second-order LTS with its init limiter (ratio_cls2), and the standard set against HLLC-1 with substeps (QS-scaled MSE, as lts_check / evaluate).
*_h: first 12 steps; med_cls: median per-problem ratio; n_neg: rho or p <= 0 at some step.

python train_wave.py --out runs/wave_c4 [--cfl 4] [--schedule steps:lr:nx:nt,...] [--speeds einfeldt] [--device cuda]
'''
import argparse
import json
import math
import os
import time
import numpy as np
import torch

from euler1d.neural import pair_norm, scaling, waves as wv
from euler1d.neural.baseline import first_order
from euler1d.neural.evaluate import n_sub
from euler1d.neural import recon as rc
from euler1d.neural.wave_attn import WaveAttn
from infrastructure.nfv_dataset import SPLITS, XF, from_states, make_set, save_set, load_set
from lts_check import STRONG, bad
from train_nfv import parse_schedule

DX = 1e-3
H = 12
SCHEDULE = '2000:1e-3:50:4,2000:3e-4:100:8,1000:1e-4:200:16'


def sample_suite(n, rng, gamma=1.4):
    '''suite problems with each rho, p x 10^U(-0.3, 0.3), each u x U(0.7, 1.3) + U(-0.2, 0.2) a_max, mirrored half the
    time; resampled if the gas would come within 10% of vacuum'''
    S, out = np.array(list(STRONG.values())), []
    while len(out) < n:
        s = S[rng.integers(len(S))].copy()
        s[:, 0] *= 10 ** rng.uniform(-0.3, 0.3, 2)
        s[:, 2] *= 10 ** rng.uniform(-0.3, 0.3, 2)
        c = np.sqrt(gamma * s[:, 2] / s[:, 0])
        s[:, 1] = s[:, 1] * rng.uniform(0.7, 1.3, 2) + rng.uniform(-0.2, 0.2, 2) * c.max()
        if s[1, 1] - s[0, 1] > 0.9 * 2 / (gamma - 1) * c.sum():
            continue
        out.append(s[::-1] * [1, -1, 1] if rng.random() < 0.5 else s)
    out = np.array(out)
    return out[:, 0], out[:, 1], rng.uniform(*XF, n)


def get(a, split, n, nx, nt, kind):
    G = 3 * math.ceil(a.cfl)  # model speeds reach e^d_max x the classical ones
    if a.arch in ('trans', 'attn'):
        G = max(G, 3 * (math.ceil(a.cfl) + 1))
    path = os.path.join(a.data_dir, f'{kind}_{split}_nx{nx}_nt{nt}_cfl{a.cfl:g}_g{G}'
                                    f'_s{a.data_seed}_n{n}.npz')
    if os.path.exists(path):
        return load_set(path)
    os.makedirs(a.data_dir, exist_ok=True)
    if kind == 'suite':
        pl, pr, xf = sample_suite(n, np.random.default_rng([a.data_seed, SPLITS[split], 8]))
        d = from_states(pl, pr, xf, nx, nt, DX, a.cfl, G=G, dtype=np.float64)
    else:
        d = make_set(n, nx, nt, DX, split, a.data_seed, a.cfl, G=G, dtype=np.float64, strong=kind == 'strong')
    save_set(path, d)
    return d


def scales(d):
    rho = np.maximum(d['pl'][:, 0], d['pr'][:, 0])
    s = np.stack([rho, rho * d['smax'], rho * d['smax']**2], 1)
    return torch.as_tensor(s).view(-1, 1, 3, 1)


def rollout(Q, G, dt, sch):
    if 'pair' in sch:
        return pair_norm.rollout(sch['pair'], Q, G, dt, DX)
    return wv.rollout(Q, G, dt, DX, **sch)[0]


def run(d, sch, dev='cpu', chunk=50):
    '''sch: waves.rollout keywords (speeds, net, recon) or dict(pair=model)'''
    Q, dt, G = torch.as_tensor(d['Q'], device=dev), torch.as_tensor(d['dt'], device=dev), int(d['G'])
    with torch.no_grad():
        return torch.cat([rollout(Q[i:i + chunk], G, dt[i:i + chunk], sch).cpu()
                          for i in range(0, len(Q), chunk)])


def mse(P, d, sc, last=None):
    G = int(d['G'])
    ref = torch.as_tensor(d['Q'])[..., G:-G]
    e = ((P - ref) / sc)[:, 1:last].pow(2).mean((1, 2, 3))
    return torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))


def scheme(model):
    if model.kind == 'pair':
        return dict(pair=model)
    if model.kind == 'recon':
        return dict(speeds=model.speeds, net=model.wave, recon=model)
    if model.kind == 'band':
        return dict(speeds='exact', bands=model)
    return dict(speeds=model.speeds, net=model, bands=model.bands)


def evaluate(model, ev, dev='cpu'):
    r = {}
    for name, (d, base) in ev.items():
        P = run(d, scheme(model), dev)
        e, eh = mse(P, d, base['sc']), mse(P, d, base['sc'], H + 1)
        r[name] = dict(n_bad=int(torch.isinf(e).sum()), n_neg=int(bad(P).sum()), med_cls=(base['cls'] / e).median().item(),
                       ratio_h=(base['cls_h'].mean() / eh.mean()).item(), win_h=(eh < base['cls_h']).double().mean().item())
        for k in ('cls', 'cls2', 'hllc'):
            if k in base:
                r[name].update({f'ratio_{k}': (base[k].mean() / e.mean()).item(), f'win_{k}': (e < base[k]).double().mean().item()})
    return r


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--cfl', type=float, default=4.0)
    p.add_argument('--schedule', default=SCHEDULE)
    p.add_argument('--n_train', type=int, default=1024, help='per kind (standard, strong)')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--arch', default='wave', choices=['wave', 'recon', 'trans', 'attn', 'band'])
    p.add_argument('--train_on', default='both', choices=['both', 'suite'])
    p.add_argument('--waves', type=int, default=0, help='recon: also wave attention on the half-cell waves')
    p.add_argument('--init_lim', default=None, choices=rc.NAMES, help='recon / band: limiter with 90%% weight at init (minmod / mc)')
    p.add_argument('--speeds', default='einfeldt', choices=['davis', 'einfeldt', 'exact'])
    p.add_argument('--bands', default=None, choices=list(wv.BAND_LIM), help='wave + exact: classical bands underneath')
    p.add_argument('--emb', type=int, default=32)
    p.add_argument('--dk', type=int, default=16, help='wave attention')
    p.add_argument('--d_max', type=float, default=0.5, help='wave attention')
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--n_eval', type=int, default=100)
    p.add_argument('--eval_every', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data_seed', type=int, default=0)
    p.add_argument('--data_dir', default='generated_wave')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=0, help='torch CPU threads (0: default)')
    a = p.parse_args(argv)
    if a.bands and (a.arch != 'wave' or a.speeds != 'exact'):
        p.error('--bands needs --arch wave --speeds exact')
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    a.init_lim = a.init_lim or ('mc' if a.arch == 'band' else 'minmod')
    if a.arch == 'band':
        a.speeds = 'exact'
        model = rc.BandModel(a.cfl, a.emb, rc.NAMES.index(a.init_lim))
    elif a.arch == 'recon':
        model = rc.ReconModel(a.cfl, a.emb, rc.NAMES.index(a.init_lim), a.waves, a.speeds, dk=a.dk, d_max=a.d_max)
    elif a.arch in ('trans', 'attn'):
        model = pair_norm.build(a.cfl, 'attn' if a.arch == 'attn' else 'transport')
    else:
        model = WaveAttn(a.cfl, emb=a.emb, dk=a.dk, speeds=a.speeds, d_max=a.d_max, bands=a.bands)
    model = model.double().to(a.device)
    print(f'{type(model).__name__}: {sum(p.numel() for p in model.parameters())} parameters')

    qs = torch.as_tensor(scaling.QS).view(1, 1, 3, 1)
    ev = {}
    kinds = ['std', 'strong'] if a.train_on == 'both' else ['suite']
    for name in dict.fromkeys(['std', 'strong'] + kinds):
        d = get(a, 'eval', a.n_eval, 200, round(200 / a.cfl), name)
        sc = qs if name == 'std' else scales(d)  # standard set: same metric as lts_check / evaluate
        P = run(d, dict(speeds=a.speeds, bands=a.bands if a.arch == 'wave' else None), a.device)  # cls: model at d = 0
        base = dict(sc=sc, cls=mse(P, d, sc), cls_h=mse(P, d, sc, H + 1))
        if a.arch == 'band':
            base['cls2'] = mse(run(d, dict(speeds='exact', bands=a.init_lim), a.device), d, sc)
        if a.arch == 'recon':
            base['cls2'] = mse(run(d, dict(speeds=a.speeds, recon=rc.fixed(rc.NAMES.index(a.init_lim))), a.device), d, sc)
        if name == 'std':
            G = int(d['G'])
            Pb = torch.as_tensor(first_order(d['Q'], G, d['dt'], DX, 1.4, n_sub(a.cfl)))
            base['hllc'] = mse(Pb, d, sc)
        ev[name] = (d, base)
    r0 = evaluate(model, ev, a.device)
    print('init', json.dumps(r0))

    opt = torch.optim.Adam(model.parameters())
    log = open(os.path.join(a.out, 'log.jsonl'), 'a')
    step, best, t0, n_skip = 0, -1.0, time.time(), 0
    for steps, lr, nx, nt in parse_schedule(a.schedule):
        ds = [get(a, 'train', a.n_train, nx, nt, k) for k in kinds]
        Q = torch.cat([torch.as_tensor(d['Q']) for d in ds]).to(a.device)
        dt = torch.cat([torch.as_tensor(d['dt']) for d in ds]).to(a.device)
        sc = torch.cat([scales(d) for d in ds]).to(a.device)
        G = int(ds[0]['G'])
        for g in opt.param_groups:
            g['lr'] = lr
        for _ in range(steps):
            i = torch.randint(len(Q), (a.batch_size,))
            P = rollout(Q[i], G, dt[i], scheme(model))
            loss = ((P - Q[i][..., G:-G]) / sc[i])[:, 1:].pow(2).mean()
            opt.zero_grad()
            if torch.isfinite(loss):
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
                if torch.isfinite(gn):
                    opt.step()
                else:
                    n_skip += 1
            else:
                n_skip += 1
            step += 1
            if step % a.eval_every == 0:
                r = evaluate(model, ev, a.device)
                rec = dict(step=step, nx=nx, nt=nt, loss=loss.item(), skipped=n_skip, time=time.time() - t0, **r)
                log.write(json.dumps(rec) + '\n')
                log.flush()
                print(json.dumps(rec))
                score = math.prod(r[k]['ratio_cls'] for k in kinds) ** (1 / len(kinds))
                if score > best and sum(r[k]['n_bad'] for k in kinds) == 0:
                    best = score
                    model.save(os.path.join(a.out, 'model_best.pt'), step=step, args=vars(a))
    model.save(os.path.join(a.out, 'model_final.pt'), step=step, args=vars(a))
    r = evaluate(model, ev, a.device)
    json.dump(dict(init=r0, final=r, best_score=best, steps=step, skipped=n_skip, time=time.time() - t0,
                   args=vars(a)), open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    print('final', json.dumps(r))


if __name__ == '__main__':
    main()
