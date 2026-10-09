"""Explicit new experiment. Import/help never fit, infer, score, or start a clock."""
import argparse
import os
import time
from pathlib import Path
from research import phasepair_residual_gru__support as io


def load_inputs(packet):
    from research.phasepair_residual_gru_features import load_cached_inputs
    return load_cached_inputs(packet)




def worker(stage, seed, representation):
    if (seed not in (7143, 8143, 9143) or representation not in ('fc24', 'fc24_linear4')
        or stage != f'{representation}-seed{seed}'):
        raise RuntimeError('Fixed seed/stage only')
    packet, ps = io.gate(); folder = io.HERE / stage
    if os.environ.get('PHASEPAIR_RESIDUAL_GRU_PACKET') != ps:
        raise RuntimeError('Supervisor packet missing')
    io.save(folder / 'worker-identity-request.json', dict(actual_worker_pid=os.getpid(), packet_sha256=ps,
        self_OS_birth=io.birth(os.getpid())), exclusive=True)
    deadline = time.monotonic() + 60
    while not (folder / 'worker-ownership.json').exists():
        if (io.HERE / 'STOP').exists() or time.monotonic() >= deadline:
            raise RuntimeError('Native ownership unavailable')
        time.sleep(.02)
    guard = io.Guard(folder, ps, io.read(io.HERE / 'budget.json')); guard.check()
    # Scientific imports only after native membership and direct-parent/birth checks.
    import torch
    from research import phasepair_residual_gru_predictor as predictor
    rows, caches, baseline = load_inputs(packet)
    def save_checkpoint(name, value):
        path = folder / name; path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.pt.tmp'); torch.save(value, tmp); tmp.replace(path)
    result = predictor.fit(rows['train'], caches['train'], rows['validation'], caches['validation'], seed,
                          guard, lambda name, value: io.save(folder / name, value), save_checkpoint, representation)
    # Saved first-head validation baseline is reused exactly, never rescored here.
    if stage == 'fc24-seed7143':
        io.save(folder / 'reused-baseline.json', baseline)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', '_worker'))
    parser.add_argument('stage', nargs='?'); parser.add_argument('seed', nargs='?', type=int)
    parser.add_argument('representation', nargs='?')
    args = parser.parse_args()
    if args.action == 'run':
        io.supervise(None)
    else:
        worker(args.stage, args.seed, args.representation)


if __name__ == '__main__':
    main()
