"""PACS I0 diagnostic only. Main seed, shuffle seed and view seed are independent."""
import hashlib
import itertools
import random
import subprocess
import sys
from pathlib import Path
from run_i_matrix_phase1 import build_runs


def name(i, s, v):
    if i == s == v:
        return f"PACS_I0_codexcheck16_seed{i}"
    return f"PACS_I0_cross16s{s}v{v}_seed{i}"


def train(i, s, v):
    import numpy as np
    import torch
    from main_cached import CachedTrainingSession
    from args import get_args
    key, cmd, _ = build_runs(["PACS"], [i], .5, f"cross16s{s}v{v}")[0]
    assert key == name(i, s, v)
    sys.argv = cmd[1:]
    args = get_args()
    torch.manual_seed(i)
    random.seed(i)
    np.random.seed(i)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    session = CachedTrainingSession(args)
    assert session.train_loader.sampler.generator is session._shuffle_gen
    for key, gen, seed in [("shuffle", session._shuffle_gen, s*1000003+7),
                           ("view", session.train_loader.dataset.view_gen, v*1000003+11)]:
        gen.manual_seed(seed)
        session.rng_audit[key+"_seed"] = seed
        session.rng_audit[key+"_state_sha256"] = hashlib.sha256(gen.get_state().numpy().tobytes()).hexdigest()
    session.rng_audit["note"] = "PACS crossed seeds diagnostic only"
    session.run()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        train(*map(int, sys.argv[1:]))
    else:
        for seeds in itertools.product((1, 4), repeat=3):
            key = name(*seeds)
            if Path(f"logs/results/{key}.json").exists() and Path(f"checkpoints/{key}_final.pth").exists():
                continue
            if len(set(seeds)) == 1:
                raise ValueError("Run I0 --seeds 1,4 --run_suffix codexcheck16 first")
            print(key, flush=True)
            with open(f"logs/{key}.log", "x") as log:
                subprocess.run([sys.executable, __file__, *map(str, seeds)], stdout=log,
                               stderr=subprocess.STDOUT, check=True)
