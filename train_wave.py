'''
Train WaveAttn (wave-token attention, milestone 2) at CFL C, per-sample dt, on random Riemann problems:
standard ranges + strong set (nfv_dataset.sample_strong), half each. Loss: MSE over the rollout of the conserved
variables scaled per sample by (rho_max, rho_max smax, rho_max smax^2), so strong and standard problems weigh alike.
Eval: ratio = error of the classical LTS scheme / error of the model (> 1: attention helps), and the standard set
also against HLLC-1 with substeps (QS-scaled MSE, as lts_check / evaluate).

python train_wave.py --out runs/wave_c4 [--cfl 4] [--schedule steps:lr:nx:nt,...] [--speeds einfeldt] [--device cuda]
'''
import argparse
import json
import math
import os
import time
import numpy as np
import torch

from euler1d.neural import scaling, waves as wv
from euler1d.neural.baseline import first_order
from euler1d.neural.evaluate import n_sub
from euler1d.neural.wave_attn import WaveAttn
from infrastructure.nfv_dataset import make_set, save_set, load_set

DX = 1e-3
SCHEDULE = '2000:1e-3:50:4,2000:3e-4:100:8,1000:1e-4:200:16'


def get(a, split, n, nx, nt, strong):
    G = 3 * math.ceil(a.cfl)  # model speeds reach e^d_max x the classical ones
    path = os.path.join(a.data_dir, f'{"strong" if strong else "std"}_{split}_nx{nx}_nt{nt}_cfl{a.cfl:g}_g{G}'
                                    f'_s{a.data_seed}_n{n}.npz')
    if os.path.exists(path):
        return load_set(path)
    os.makedirs(a.data_dir, exist_ok=True)
    d = make_set(n, nx, nt, DX, split, a.data_seed, a.cfl, G=G, dtype=np.float64, strong=strong)
    save_set(path, d)
    return d


def scales(d):
    rho = np.maximum(d['pl'][:, 0], d['pr'][:, 0])
    s = np.stack([rho, rho * d['smax'], rho * d['smax']**2], 1)
    return torch.as_tensor(s).view(-1, 1, 3, 1)


def run(d, net, speeds, dev='cpu', chunk=50):
    Q, dt, G = torch.as_tensor(d['Q'], device=dev), torch.as_tensor(d['dt'], device=dev), int(d['G'])
    with torch.no_grad():
        return torch.cat([wv.rollout(Q[i:i + chunk], G, dt[i:i + chunk], DX, speeds=speeds, net=net)[0].cpu()
                          for i in range(0, len(Q), chunk)])


def mse(P, d, sc):
    G = int(d['G'])
    ref = torch.as_tensor(d['Q'])[..., G:-G]
    e = ((P - ref) / sc)[:, 1:].pow(2).mean((1, 2, 3))
    return torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))


def evaluate(model, ev, speeds, dev='cpu'):
    r = {}
    for name, (d, base) in ev.items():
        e = mse(run(d, model, speeds, dev), d, base['sc'])
        r[name] = dict(ratio_cls=(base['cls'].mean() / e.mean()).item(), win_cls=(e < base['cls']).double().mean().item(),
                       n_bad=int(torch.isinf(e).sum()))
        if 'hllc' in base:
            r[name].update(ratio_hllc=(base['hllc'].mean() / e.mean()).item(), win_hllc=(e < base['hllc']).double().mean().item())
    return r


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--cfl', type=float, default=4.0)
    p.add_argument('--schedule', default=SCHEDULE)
    p.add_argument('--n_train', type=int, default=1024, help='per kind (standard, strong)')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--speeds', default='einfeldt', choices=['davis', 'einfeldt'])
    p.add_argument('--emb', type=int, default=32)
    p.add_argument('--dk', type=int, default=16)
    p.add_argument('--d_max', type=float, default=0.5)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--n_eval', type=int, default=100)
    p.add_argument('--eval_every', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data_seed', type=int, default=0)
    p.add_argument('--data_dir', default='generated_wave')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=0, help='torch CPU threads (0: default)')
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    model = WaveAttn(a.cfl, emb=a.emb, dk=a.dk, speeds=a.speeds, d_max=a.d_max).double().to(a.device)
    print(f'WaveAttn: {sum(p.numel() for p in model.parameters())} parameters')

    qs = torch.as_tensor(scaling.QS).view(1, 1, 3, 1)
    ev = {}
    for name, strong in (('std', False), ('strong', True)):
        d = get(a, 'eval', a.n_eval, 200, round(200 / a.cfl), strong)
        sc = qs if not strong else scales(d)  # standard set: same metric as lts_check / evaluate
        base = dict(sc=sc, cls=mse(run(d, None, a.speeds, a.device), d, sc))
        if not strong:
            G = int(d['G'])
            Pb = torch.as_tensor(first_order(d['Q'], G, d['dt'], DX, 1.4, n_sub(a.cfl)))
            base['hllc'] = mse(Pb, d, sc)
        ev[name] = (d, base)
    r0 = evaluate(model, ev, a.speeds, a.device)
    print('init', json.dumps(r0))

    opt = torch.optim.Adam(model.parameters())
    log = open(os.path.join(a.out, 'log.jsonl'), 'a')
    step, best, t0, n_skip = 0, -1.0, time.time(), 0
    for steps, lr, nx, nt in [(int(s), float(l), int(x), int(t)) for s, l, x, t in (c.split(':') for c in a.schedule.split(','))]:
        ds = [get(a, 'train', a.n_train, nx, nt, s) for s in (False, True)]
        Q = torch.cat([torch.as_tensor(d['Q']) for d in ds]).to(a.device)
        dt = torch.cat([torch.as_tensor(d['dt']) for d in ds]).to(a.device)
        sc = torch.cat([scales(d) for d in ds]).to(a.device)
        G = int(ds[0]['G'])
        for g in opt.param_groups:
            g['lr'] = lr
        for _ in range(steps):
            i = torch.randint(len(Q), (a.batch_size,))
            P, _ = wv.rollout(Q[i], G, dt[i], DX, speeds=a.speeds, net=model)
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
                r = evaluate(model, ev, a.speeds, a.device)
                rec = dict(step=step, nx=nx, nt=nt, loss=loss.item(), skipped=n_skip, time=time.time() - t0, **r)
                log.write(json.dumps(rec) + '\n')
                log.flush()
                print(json.dumps(rec))
                score = math.sqrt(r['std']['ratio_cls'] * r['strong']['ratio_cls'])
                if score > best and r['std']['n_bad'] + r['strong']['n_bad'] == 0:
                    best = score
                    model.save(os.path.join(a.out, 'model_best.pt'), step=step, args=vars(a))
    model.save(os.path.join(a.out, 'model_final.pt'), step=step, args=vars(a))
    r = evaluate(model, ev, a.speeds, a.device)
    json.dump(dict(init=r0, final=r, best_score=best, steps=step, skipped=n_skip, time=time.time() - t0,
                   args=vars(a)), open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    print('final', json.dumps(r))


if __name__ == '__main__':
    main()
