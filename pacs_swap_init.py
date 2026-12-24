"""Replace only the initial linear layer in PACS I0 seeds 4/5 with seed 1."""
import sys
import subprocess
from pathlib import Path
from run_i_matrix_phase1 import build_runs


def worker(seed):
    import torch, random
    import numpy as np
    from main_cached import CachedTrainingSession
    from args import get_args
    name, cmd, _ = build_runs(["PACS"],[seed],.5,"swap16")[0]
    sys.argv = cmd[1:]
    args = get_args()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    session = CachedTrainingSession(args)
    path = "logs/pacs_swap16_init1.pt"
    layer = session.model.classifier[2]
    if seed == 1:
        torch.save(layer.state_dict(), path)
        return
    layer.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    session.rng_audit["note"] = "Only Linear weight and bias copied from initial seed1"
    session.run()
    if seed == 4:
        def load(key):
            return torch.load(f"checkpoints/{key}_final.pth",map_location="cpu",weights_only=False)
        a,b = load(name),load("PACS_I0_cross16s4v4_seed1")
        assert all(torch.equal(a[k],b[k]) for k in a)
        print("Exact match", flush=True)


if __name__ == "__main__":
    if len(sys.argv)>1:
        worker(int(sys.argv[1]))
    else:
        for s in (1,4,5):
            with Path(f"logs/pacs_swap16_{s}.log").open("x") as f:
                subprocess.run([sys.executable,__file__,str(s)],stdout=f,stderr=subprocess.STDOUT,check=True)
