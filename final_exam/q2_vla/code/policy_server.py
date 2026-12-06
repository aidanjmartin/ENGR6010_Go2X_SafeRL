"""Track C: serve a fine-tuned SmolVLA checkpoint over a local socket (run in the LeRobot venv).

    ~/venvs/vla/bin/python vla/policy_server.py CHECKPOINT_DIR --port 6011
    ~/venvs/vla/bin/python vla/policy_server.py CHECKPOINT_DIR --selftest DATASET_ROOT

Request (multiprocessing.connection, pickled dict of plain types): {"image": bytes (H x W x 3 uint8), "h": H,
"w": W, "state": [4 floats], "task": str, "reset": bool}. Reply: {"action": int, "scores": [4 floats]}. The
policy's action vector is the one-hot of the mid-level action; the server takes the arg max of the first action of
the predicted chunk. Plain bytes and lists keep the client free of the server's numpy and torch versions.
"""
import argparse
import time
from multiprocessing.connection import Listener

import numpy as np
import torch


def load(ckpt, device):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, ckpt,
                                         preprocessor_overrides={"device_processor": {"device": str(device)}})
    return policy, pre, post


def act(policy, pre, post, img, state, task):
    frame = {"observation.images.camera1": torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
             "observation.state": torch.tensor(state, dtype=torch.float32), "task": task}
    batch = pre(frame)
    with torch.inference_mode():
        a = policy.select_action(batch)
        a = post(a)
    v = a.detach().float().cpu().numpy().reshape(-1)[:4]
    return int(np.argmax(v)), v.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--selftest", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, pre, post = load(a.ckpt, dev)
    if a.selftest:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/aeb_vla", root=a.selftest)
        ok, n, t0 = 0, 0, time.time()
        for i in range(0, len(ds), max(1, len(ds) // 200)):
            fr = ds[i]
            img = (fr["observation.images.camera1"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            policy.reset()
            k, v = act(policy, pre, post, img, fr["observation.state"].tolist(), fr["task"])
            ok += int(k == int(fr["action"].argmax()))
            n += 1
        print(f"selftest: {ok}/{n} frames match the expert action, {(time.time() - t0) / n * 1000:.0f} ms per call")
        return
    import threading
    lock = threading.Lock()

    def serve(conn):
        with conn:
            while True:
                try:
                    req = conn.recv()
                except (EOFError, OSError):
                    return
                img = np.frombuffer(req["image"], np.uint8).reshape(req["h"], req["w"], 3)
                with lock:                                  # one GPU call at a time; the chunk queue is per call
                    policy.reset()
                    k, v = act(policy, pre, post, img, req["state"], req["task"])
                conn.send({"action": k, "scores": v})

    with Listener(("127.0.0.1", a.port), authkey=b"aeb-vla") as L:
        print("listening", a.port, flush=True)
        while True:
            threading.Thread(target=serve, args=(L.accept(),), daemon=True).start()


if __name__ == "__main__":
    main()
