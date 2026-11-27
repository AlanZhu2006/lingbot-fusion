"""Run as python -m token_field.train_bilevel --output DIR [--device cuda]."""
import argparse
import json
import os
import signal
import time
from pathlib import Path

import torch
from .episodes import TRAIN, VAL, episode
from .phase1 import Model, objective


def runtime(device, seed):
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return torch.cuda.get_device_name()
    return 'cpu'


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def jsonfile(path, value):
    data = json.dumps(value, indent=2, allow_nan=False).encode() + b'\n'
    atomic(path, lambda f: f.write(data))


def train(args):
    name = runtime(args.device, args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = dict(steps=args.steps, train=TRAIN[:args.train_scenes], val=VAL[:args.val_scenes],
                  seed=args.seed, lr=args.lr, val_every=args.val_every)
    model = Model().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    latest, best_path, log = [out / k for k in ('checkpoint_latest.pt', 'checkpoint_best.pt',
                                                 'train_log.jsonl')]
    step, best, log_size = 0, float('inf'), 0
    if args.resume and latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError('Resume requires the same training configuration')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        step, best, log_size = state['step'], state['best'], state['log_size']
    elif latest.exists() or log.exists() and not args.resume:
        raise FileExistsError('Use a fresh directory or --resume')
    paused = False

    def stop(*_):
        nonlocal paused
        paused = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGUSR1, stop)
    print(json.dumps(dict(device=name, resumed_step=step, config=config)), flush=True)
    log.touch(exist_ok=True)
    with log.open('r+b') as stream:
        if os.fstat(stream.fileno()).st_size < log_size:
            raise IOError('Log is shorter than the committed checkpoint')
        stream.truncate(log_size)
        stream.seek(log_size)
        while step < args.steps:
            start = time.monotonic()
            scene = config['train'][step % len(config['train'])]
            visit = step // len(config['train'])
            loss, parts = objective(model, episode(scene, args.device, visit))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if not all(p.grad is not None for p in model.parameters()):
                raise RuntimeError('Disconnected outer gradient')
            lr = opt.param_groups[0]['lr']
            opt.step()
            sched.step()
            step += 1
            row = dict(step=step, scene=scene, visit=visit, loss=loss.item(), grad_norm=norm.item(),
                       lr=lr, **{k: v.item() for k, v in parts.items()})
            improved = False
            if step % args.val_every == 0 or step == args.steps:
                with torch.no_grad():
                    model.eval()
                    val = [objective(model, episode(i, args.device))[0] for i in config['val']]
                    model.train()
                row['val_loss'] = torch.stack(val).mean().item()
                improved = row['val_loss'] < best
                best = min(best, row['val_loss'])
            row.update(seconds=time.monotonic()-start, peak_vram_bytes=(
                torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0))
            record = json.dumps(row, allow_nan=False)
            stream.write((record + '\n').encode())
            stream.flush()
            print(record, flush=True)
            stopping = paused or step == args.stop_after
            if improved or stopping or step % args.save_every == 0 or step == args.steps:
                os.fsync(stream.fileno())
                # No stochastic PyTorch ops after initialization. Episode RNG is
                # regenerated from (scene_id, visit), both determined by step.
                state = dict(step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                             scheduler=sched.state_dict(), best=best, config=config,
                             log_size=stream.tell())
                if improved:
                    atomic(best_path, lambda f: torch.save(state, f))
                atomic(latest, lambda f: torch.save(state, f))
            if stopping:
                return 75 if paused else 0
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--steps', type=int, default=120)
    p.add_argument('--seed', type=int, default=3107)
    p.add_argument('--lr', type=float, default=.00018)
    p.add_argument('--train-scenes', type=int, choices=range(1, len(TRAIN)+1), default=len(TRAIN))
    p.add_argument('--val-scenes', type=int, choices=range(1, len(VAL)+1), default=len(VAL))
    p.add_argument('--save-every', type=int, default=5)
    p.add_argument('--val-every', type=int, default=24)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, help='Stop cleanly at an absolute step for preflight')
    args = p.parse_args()
    if min(args.steps, args.save_every, args.val_every, args.lr) <= 0:
        p.error('positive steps, intervals and learning rate required')
    raise SystemExit(train(args))


if __name__ == '__main__':
    main()
