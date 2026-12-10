"""Model server for Phase 2: a copy of building_sim/vla/hserver.py (the Nov 30 hybrid study's server) with one more
request type, "ask_image" (a free question about an image, answered by the vision-language model with greedy
decoding). Run in the LeRobot environment through building_sim/results/hybrid/gpu_guard.sh:

    cd ~/Go2X_Tello_Team/building_sim/results/hybrid
    ./gpu_guard.sh ../phase2/logs/models_6051.out env HF_HUB_OFFLINE=1 ~/venvs/vla/bin/python \
        ~/Go2X_Tello_Team/phase2/hserver_p2.py --port 6051 --vlm models/qwen3vl2b \
        --policy subgoal=work/train_subgoal/checkpoints/004000/pretrained_model

Deterministic at run time: the vision-language model decodes greedily (arg max), and SmolVLA's flow-matching sampler
starts from a fixed zero noise vector, so the same input always gives the same output.

Requests (multiprocessing.connection, plain types):
  {"op": "subgoal" | "midlevel", "kind", "image": bytes, "bev": bytes or absent, "h", "w", "state": [..], "task"}
      -> {"action": [floats], "s": seconds}
  {"op": "verify", "image", "h", "w", "who", "bearing": rad, "target": "red chair"} -> {"yes": bool, "text", "s"}
  {"op": "ground", "text": instruction, "rooms": [...]} -> {"text": model output, "s"}
  {"op": "ask_image", "image", "h", "w", "text", "n": max new tokens} -> {"text": model output, "s"}
"""
import argparse
import threading
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Policy:
    def __init__(self, ckpt):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        self.p = SmolVLAPolicy.from_pretrained(ckpt).to(DEV).eval()
        self.pre, self.post = make_pre_post_processors(self.p.config, ckpt,
                                                       preprocessor_overrides={"device_processor": {"device": str(DEV)}})
        self.noise = torch.zeros(1, self.p.config.chunk_size, self.p.config.max_action_dim, device=DEV)

    def __call__(self, r):
        im = lambda b: torch.from_numpy(np.frombuffer(b, np.uint8).reshape(r["h"], r["w"], 3).copy()).permute(2, 0, 1).float() / 255.0  # noqa: E731
        fr = {"observation.images.camera1": im(r["image"]), "observation.state": torch.tensor(r["state"], dtype=torch.float32),
              "task": r["task"]}
        if r.get("bev") is not None:
            fr["observation.images.camera2"] = im(r["bev"])
        with torch.inference_mode():
            self.p.reset()
            a = self.post(self.p.select_action(self.pre(fr), noise=self.noise.clone()))
        return a.detach().float().cpu().numpy().reshape(-1).tolist()


class VLM:
    def __init__(self, path):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(path)
        self.m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to(DEV).eval()

    def ask(self, text, image=None, n=8):
        from PIL import Image
        content = ([{"type": "image", "image": Image.fromarray(image)}] if image is not None else []) + [{"type": "text", "text": text}]
        inp = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            out = self.m.generate(**inp, max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def verify(self, r):
        img = np.frombuffer(r["image"], np.uint8).reshape(r["h"], r["w"], 3).copy()
        hf = np.radians(90 if r["who"] == "dog" else 70) / 2
        # crop a window around the suspect's bearing (pinhole camera), full height; keep context on both sides
        u = (0.5 - np.tan(np.clip(r["bearing"], -hf * 0.95, hf * 0.95)) / np.tan(hf) / 2) * r["w"]
        half = r["w"] // 3
        c = img[:, max(0, int(u) - half):min(r["w"], int(u) + half)]
        t = self.ask(f"Is there a {r['target']} in this image? Answer yes or no.", c, 4)
        return {"yes": t.lower().startswith("yes"), "text": t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=6021)
    ap.add_argument("--vlm", default=None)
    ap.add_argument("--policy", action="append", default=[])
    a = ap.parse_args()
    pol = {p.split("=", 1)[0]: Policy(p.split("=", 1)[1]) for p in a.policy}
    vlm = VLM(a.vlm) if a.vlm else None
    lock = threading.Lock()

    def serve(conn):
        with conn:
            while True:
                try:
                    r = conn.recv()
                except (EOFError, OSError):
                    return
                with lock:
                    t0 = time.perf_counter()
                    try:
                        if r["op"] in ("subgoal", "midlevel"):
                            out = {"action": pol[r["kind"]](r)}
                        elif r["op"] == "verify":
                            out = vlm.verify(r)
                        elif r["op"] == "ask_image":
                            img = np.frombuffer(r["image"], np.uint8).reshape(r["h"], r["w"], 3).copy()
                            out = {"text": vlm.ask(r["text"], img, r.get("n", 8))}
                        else:
                            out = {"text": vlm.ask(r["text"], None, r.get("n", 80))}
                    except Exception as e:  # noqa: BLE001
                        print("error", repr(e), flush=True)
                        out = {"action": [0.0] * 5, "yes": True, "text": "", "error": repr(e)}
                    out["s"] = time.perf_counter() - t0
                conn.send(out)

    with Listener(("127.0.0.1", a.port), authkey=b"aeb-vla") as L:
        print("listening", a.port, flush=True)
        while True:
            try:
                c = L.accept()
            except Exception as e:  # noqa: BLE001  a failed handshake must not stop the server
                print("accept failed:", repr(e), flush=True)
                continue
            threading.Thread(target=serve, args=(c,), daemon=True).start()


if __name__ == "__main__":
    main()
