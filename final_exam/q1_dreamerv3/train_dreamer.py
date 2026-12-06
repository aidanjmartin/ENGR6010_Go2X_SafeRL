"""Train DreamerV3 (dreamerv3-torch) on the Go2 X navigation task.

dreamerv3-torch is cloned at a pinned commit by setup_dreamer.sh (path in $DREAMER_DIR, default third_party/dreamerv3-torch
at the repository root). Nothing in it is edited: this launcher imports its `dreamer` module, replaces `make_env` with
one that builds Go2DreamerEnv, and merges configs_go2.yaml on top of its configs.yaml.

    python final_exam/q1_dreamerv3/train_dreamer.py --configs go2_nav --logdir runs/dreamer/go2_nav_s0 --seed 0
    python final_exam/q1_dreamerv3/train_dreamer.py --configs go2_nav go2_smoke --logdir /tmp/smoke   # CPU check

The run directory gets train_eps/ and eval_eps/ (every episode as .npz, the replay buffer), metrics.jsonl,
TensorBoard events and latest.pt (agent and optimizer state; a rerun with the same --logdir resumes).
"""
import argparse
import os
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
DREAMER_DIR = pathlib.Path(os.environ.get("DREAMER_DIR", REPO / "third_party" / "dreamerv3-torch"))
sys.path[:0] = [str(HERE), str(REPO), str(DREAMER_DIR)]

import dreamer  # noqa: E402  (dreamerv3-torch)
import tools  # noqa: E402

from go2_dreamer_env import Go2DreamerEnv  # noqa: E402


def make_env(config, mode, id):
    seed = config.seed * 1000 + id + (500 if mode == "eval" else 0)
    return Go2DreamerEnv(seed=seed)


def load_config(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["go2_nav"])
    args, remaining = parser.parse_known_args(argv)
    # ruamel (YAML 1.2), as dreamerv3-torch uses: PyYAML (YAML 1.1) reads values such as 3e-5 as strings
    from ruamel.yaml import YAML
    load = YAML(typ="safe", pure=True).load
    configs = load((DREAMER_DIR / "configs.yaml").read_text())
    configs.update(load((HERE / "configs_go2.yaml").read_text()))

    def update(base, new):
        for k, v in new.items():
            if isinstance(v, dict) and k in base:
                update(base[k], v)
            else:
                base[k] = v

    merged = {}
    for name in ["defaults", *args.configs]:
        update(merged, configs[name])
    parser = argparse.ArgumentParser()
    for key, value in sorted(merged.items()):
        t = tools.args_type(value)
        parser.add_argument(f"--{key}", type=t, default=t(value))
    return parser.parse_args(remaining)


def default_mlp_device(device):
    """networks.MLP defaults to device="cuda", and the encoder builds its MLP without passing a device. Point that
    default at config.device so CPU runs (the smoke test) work; on a CUDA machine this changes nothing."""
    import inspect

    import networks
    init = networks.MLP.__init__
    params = inspect.signature(init).parameters
    names = list(params)[1:]

    def patched(self, *args, **kwargs):
        if "device" not in kwargs and len(args) <= names.index("device"):
            kwargs["device"] = device
        init(self, *args, **kwargs)

    networks.MLP.__init__ = patched


if __name__ == "__main__":
    config = load_config(sys.argv[1:])
    if not str(config.device).startswith("cuda"):
        default_mlp_device(config.device)
    dreamer.make_env = make_env
    logdir = pathlib.Path(config.logdir).expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "config.yaml").write_text(yaml.safe_dump({k: v for k, v in sorted(vars(config).items())
                                                         if not callable(v)}, sort_keys=False))
    dreamer.main(config)
