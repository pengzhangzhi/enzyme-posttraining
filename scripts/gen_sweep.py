#!/usr/bin/env python3
"""Write one sweep config per hyperparameter point.

Sweep configs inherit from configs/default.yaml directly (``_base_`` is resolved
one level only), so every objective-specific key is spelled out here.

    ./env/bin/python scripts/gen_sweep.py bon eta 5 10 20 40
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "sweep"

OBJ = {
    "bon": dict(objective="best_of_n", comment="best-of-10 activity"),
    "hv": dict(objective="hypervolume", comment="expected hypervolume",
               extra={"reference_point": [0.0, 0.0]}),
    "pref": dict(objective="preference_best_of_n",
                 comment="preference-averaged best-of-10",
                 extra={"n_alpha": 16}),
}
# Defaults for the knobs we sweep; anything not overridden falls through to
# configs/default.yaml.
BASE = dict(eta=3.0, learning_rate=1.0e-5, batch_size=256,
            micro_batch_size=256, M=32, N=10)


def write(fam: str, **kw) -> Path:
    spec = OBJ[fam]
    p = dict(BASE, **kw)
    # Keep per-forward memory bounded no matter how big the rollout batch is.
    p["micro_batch_size"] = min(p["micro_batch_size"], p["batch_size"])
    tag = "_".join(f"{k}{_fmt(v)}" for k, v in sorted(kw.items()))
    name = f"{fam}_{tag}"
    lines = [f"# Sweep: {spec['comment']} -- {tag}",
             "_base_: ../default.yaml",
             f"run_name: {name}",
             f"objective: {spec['objective']}"]
    for k, v in sorted(p.items()):
        lines.append(f"{k}: {_yaml(v)}")
    for k, v in (spec.get("extra") or {}).items():
        lines.append(f"{k}: {_yaml(v)}")
    path = OUT / f"{name}.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(v):
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return s.replace("-", "").replace(".", "p").replace("e0", "e")


def _yaml(v):
    if isinstance(v, list):
        return "[" + ", ".join(_yaml(x) for x in v) + "]"
    if isinstance(v, float):
        # YAML 1.1 only reads an exponent form as a float when it has both a
        # decimal point and a signed exponent; "1e-05" would load as a string.
        return f"{v:.10e}".rstrip() if abs(v) < 1e-3 else repr(v)
    return str(v)


FLOAT = ("eta", "learning_rate", "alpha")


def _parse(kv: str):
    k, v = kv.split("=", 1)
    return k, (float(v) if k in FLOAT else int(v))


if __name__ == "__main__":
    # gen_sweep.py <bon|hv> eta=10 lr-style key=value ...        -> one config
    # gen_sweep.py <bon|hv> eta=10 learning_rate=3e-6,1e-5       -> cross product
    import itertools
    fam, *kvs = sys.argv[1:]
    grids = []
    for kv in kvs:
        k, raw = kv.split("=", 1)
        cast = float if k in FLOAT else int
        grids.append([(k, cast(v)) for v in raw.split(",")])
    for combo in itertools.product(*grids):
        print(write(fam, **dict(combo)).relative_to(ROOT))
