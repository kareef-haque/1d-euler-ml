import argparse
import math
import copy
import json
import os
import time
import numpy as np
import torch

from infrastructure.nfv_dataset import make_set, save_set, load_set, fname
from euler1d.neural import scaling, stepper, consistency
from euler1d.neural import evaluate as ev
from euler1d.neural.model import build
from euler1d.neural.diagnostics import consistency_error

SCHEDULE = '10000:1e-4:10:10,20000:1e-5:50:50,20000:5e-6:100:100,20000:1e-6:200:200'


class Restart(Exception):
    pass


def bad(gn, loss):
    return (not np.isfinite(gn)) or gn < 1e-9 or (not np.isfinite(loss))


def parse_schedule(s):
    return [(int(a), float(b), int(c), int(d)) for a, b, c, d in (x.split(':') for x in s.split(','))]


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--arch', default='nfv', choices=['nfv', 'ws', 'pair'],
                   help='ws = weighted stencil + Riemann solver (a fixed at 6); pair = pairwise exchange (a = 6k)')
    p.add_argument('--k', type=int, default=0, help='pair: max hop in cells (0 = ceil(cfl) + 1)')
    p.add_argument('--pair_mode', default='free', choices=['free', 'transport', 'attn', 'split'], help='pair only')
    p.add_argument('--split_limit', type=int, default=1, choices=[0, 1], help='split: positivity limiter')
    p.add_argument('--emb', type=int, default=16, help='attn: embedding size per cell')
    p.add_argument('--dk', type=int, default=8, help='attn: query/key size')
    p.add_argument('--attn_prior', type=int, default=0, choices=[0, 1], help='attn: flow prior on the scores')
    p.add_argument('--riemann', default='hllc', choices=['hllc', 'rusanov'], help='ws only')
    p.add_argument('--integrator', default='rk3', choices=['rk3', 'euler'], help='ws only (nfv always uses euler)')
    p.add_argument('--a', type=int, default=2)
    p.add_argument('--b', type=int, default=1)
    p.add_argument('--act', default='ELU', choices=['ELU', 'ReLU', 'Tanh'])
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--hidden', type=int, default=15)
    p.add_argument('--schedule', default=SCHEDULE)
    p.add_argument('--n_train', type=int, default=2048)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--loss_coef', type=float, default=1.0)
    p.add_argument('--cons_coef', type=float, default=0.0, help='weight of the consistency penalty (0 = off)')
    p.add_argument('--cons_states', default='mix', choices=['data', 'box', 'mix'], help='where the penalty is evaluated')
    p.add_argument('--cons_umax', type=float, default=450.0, help='velocity range of the box states (m/s)')
    p.add_argument('--cons_n', type=int, default=512, help='states per step for the penalty')
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--dx', type=float, default=1e-3)
    p.add_argument('--cfl', type=float, default=0.5)
    p.add_argument('--dt_mode', default='per_sample', choices=['per_sample', 'global'], help='train, eval and test data')
    p.add_argument('--n_eval', type=int, default=100)
    p.add_argument('--eval_nx', type=int, default=200)
    p.add_argument('--eval_nt', type=int, default=400)
    p.add_argument('--eval_every', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data_seed', type=int, default=0)
    p.add_argument('--max_restarts', type=int, default=5)
    p.add_argument('--data_dir', default='generated_nfv')
    p.add_argument('--out', default=None)
    p.add_argument('--device', default='auto')
    a = p.parse_args(argv)
    if a.arch == 'ws':
        a.a = 6
    if a.arch == 'pair':
        a.k = a.k or math.ceil(a.cfl) + 1
        a.a = 6 * a.k + (2 if a.pair_mode == 'split' else 0)
        if a.pair_mode in ('transport', 'attn', 'split') and a.dt_mode != 'global':
            raise ValueError(f'pair_mode {a.pair_mode} needs --dt_mode global')
    return a


def get_set(args, split, n, nx, nt, dt_mode='per_sample'):
    G = max(3, args.a // 2)
    path = os.path.join(args.data_dir, fname(split, nx, nt, dt_mode, args.cfl))
    if os.path.exists(path):
        with np.load(path) as f:
            small = int(f['G']) < G
        if small:
            path = path[:-4] + f'_g{G}.npz'
    if os.path.exists(path):
        d = load_set(path)
        if (d['Q'].shape[0] < n or d['G'] < args.a // 2 or abs(d['dx'] - args.dx) > 1e-15
                or abs(d['cfl'] - args.cfl) > 1e-12 or d['seed'] != args.data_seed
                or d.get('dt_mode', 'per_sample') != dt_mode):
            raise ValueError(f'{path} does not match the requested settings (n, a, dx, cfl, data_seed, dt_mode); '
                             f'delete it or use another --data_dir')
        return d
    os.makedirs(args.data_dir, exist_ok=True)
    d = make_set(n, nx, nt, args.dx, split, args.data_seed, args.cfl, G=G, dt_mode=dt_mode)
    save_set(path, d)
    return d


def attempt(args, dev, out, k, ed, Pbase):
    torch.manual_seed(args.seed + k)
    model = build(args.arch, args.a, args.b, args.hidden, args.depth, args.act, args.riemann, args.integrator,
                  k=args.k, mode=args.pair_mode, cfl=args.cfl, emb=args.emb, dk=args.dk,
                  prior=args.attn_prior, limit=args.split_limit).to(dev)
    qs = torch.as_tensor(scaling.QS, dtype=torch.float32, device=dev).view(1, 1, 3, 1)
    sched = parse_schedule(args.schedule)
    step, best, t0 = 0, float('inf'), time.time()

    def save(name, **kw):
        model.cpu().save(os.path.join(out, name), gamma=1.4, cfl=args.cfl, dx=args.dx, dt_mode=args.dt_mode,
                         step=step, **kw)
        model.to(dev)

    for si, (steps, lr, nx, nt) in enumerate(sched):
        d = get_set(args, 'train', args.n_train, nx, nt, args.dt_mode)
        n = min(args.n_train, d['Q'].shape[0])
        Q = torch.from_numpy(d['Q'][:n]).to(dev, torch.float32)
        dt = torch.from_numpy(d['dt'][:n]).to(dev, torch.float32)
        G, dx = int(d['G']), float(d['dx'])
        tgt = Q[..., G:Q.shape[-1] - G]
        bs = min(args.batch_size or n, n)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        fixed = Q[:64]
        for it in range(steps):
            idx = torch.randperm(n, device=dev)[:bs]
            P = stepper.rollout(model, Q[idx], G, dt[idx], dx, 'exact')
            fit = args.loss_coef * ((P[:, args.b:] - tgt[idx][:, args.b:]) / qs).pow(2).mean()
            loss = fit
            if args.cons_coef > 0:
                loss = fit + args.cons_coef * consistency.penalty(model, Q[idx], args.cons_n, mode=args.cons_states, umax=args.cons_umax)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf')).item()
            if bad(gn, loss.item()):
                raise Restart(f'attempt {k}: stage {si} step {it}: loss={loss.item():.3e} gradnorm={gn:.3e}')
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            step += 1
            if it % args.eval_every == 0 or it == steps - 1:
                r = ev.evaluate(model, ed, Pbase, nt)
                c = consistency_error(copy.deepcopy(model).cpu())
                with torch.no_grad():
                    pen, pen_data = (consistency.penalty(model, fixed, 2000, gen=torch.Generator(device=dev).manual_seed(0),
                                                         mode=m, umax=args.cons_umax).item() for m in ('box', 'data'))
                rec = dict(attempt=k, step=step, stage=si, nx=nx, nt=nt, lr=lr, loss=loss.item(), fit=fit.item(), pen=pen, pen_data=pen_data,
                           gradnorm=gn,
                           cons={k: v.tolist() for k, v in c.items()},
                           sec=round(time.time() - t0, 1), **r)
                with open(os.path.join(out, 'log.jsonl'), 'a') as f:
                    f.write(json.dumps(rec) + '\n')
                print(f"[{si}] step {step:6d} loss={rec['loss']:.3e} fit={rec['fit']:.3e} pen={pen:.3e} (data {pen_data:.3e}) gn={gn:.2e} | L2={r['l2']:.3e} "
                      f"(base {r['base_l2']:.3e}) win={100 * r['win']:.0f}% div={r['n_div']} | "
                      f"h={nt}: L2={r['l2h']:.3e} (base {r['base_l2h']:.3e}) win={100 * r['winh']:.0f}%")
                save(f'model_{step}.pt', stage=si)
                if r['l2'] < best:
                    best = r['l2']
                    save('model_best.pt', stage=si)
    save('model_final.pt', stage=len(sched) - 1)
    return model


def main(argv=None):
    args = parse(argv)
    if any(nt <= args.b for _, _, _, nt in parse_schedule(args.schedule)):
        raise ValueError(f'every stage needs nt > b (b = {args.b})')
    dev = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                       else ('cpu' if args.device == 'auto' else args.device))
    out = args.out or os.path.join('runs', time.strftime('%Y%m%d_%H%M%S') + f'_{args.arch}_a{args.a}b{args.b}_{args.act}')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(dict(vars(args), rho_ref=scaling.RHO_REF, a_ref=scaling.A_REF), f, indent=2)
    print(f'device {dev}, output {out}')

    d = get_set(args, 'eval', args.n_eval, args.eval_nx, args.eval_nt, args.dt_mode)
    d = {k: (v[:args.n_eval] if k in ('Q', 'dt', 'smax', 'pl', 'pr', 'xf') else v) for k, v in d.items()}
    ed, Pbase = ev.prep(d, dev), ev.base_pred(d, dev)

    for k in range(args.max_restarts + 1):
        try:
            attempt(args, dev, out, k, ed, Pbase)
            return out
        except Restart as e:
            print('RESTART:', e)
    raise RuntimeError(f'training failed after {args.max_restarts + 1} attempts')


if __name__ == '__main__':
    main()