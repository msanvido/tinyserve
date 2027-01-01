"""Fresh Stage 2/3 Modal app for the completed 50M pretrain base on /vol/pretrain_work.

Uses unique app name (`tinyllmvm-50m-s2`) and unique function names so `.spawn()` handles
can never resolve to an older deployment's functions. Never runs pretrain.
"""
from __future__ import annotations

import os
import modal

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUB = os.path.join(ROOT_DIR, "pretrain", "data", "public")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.1", "pyarrow", "numpy")
    .add_local_dir(os.path.join(ROOT_DIR, "tinyllmvm"), remote_path="/root/code/tinyllmvm")
    .add_local_dir(os.path.join(ROOT_DIR, "gpu_50m"), remote_path="/root/code/gpu_50m")
    .add_local_file(os.path.join(ROOT_DIR, "pretrain", "__init__.py"), remote_path="/root/code/pretrain/__init__.py")
    .add_local_file(os.path.join(ROOT_DIR, "pretrain", "bpe_train.py"), remote_path="/root/code/pretrain/bpe_train.py")
    .add_local_dir(os.path.join(ROOT_DIR, "scripts"), remote_path="/root/code/scripts")
    .add_local_file(os.path.join(ROOT_DIR, "bench.py"), remote_path="/root/code/bench.py")
    .add_local_file(os.path.join(PUB, "gsm8k.jsonl"), remote_path="/root/code/data/gsm8k.jsonl")
    .add_local_file(os.path.join(PUB, "svamp.json"), remote_path="/root/code/data/svamp.json")
    .add_local_file(os.path.join(PUB, "bbh_multistep_arithmetic_two.json"), remote_path="/root/code/data/bbh_multistep_arithmetic_two.json")
    .add_local_file(os.path.join(PUB, "bfcl_simple.jsonl"), remote_path="/root/code/data/bfcl_simple.jsonl")
)

app = modal.App("tinyllmvm-50m-s2")
vol = modal.Volume.from_name("tinyllmvm-50m-vol", create_if_missing=True)


def _run_cmd(cmd: list[str], cwd: str = "/root/code") -> int:
    import subprocess, threading, os
    env = dict(os.environ, PYTHONPATH="/root/code", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print("Launching subprocess:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env)
    stop_ev = threading.Event()

    def commit_loop():
        while not stop_ev.wait(25):
            try:
                vol.commit()
            except Exception as e:
                print("volume commit warning:", e, flush=True)

    t = threading.Thread(target=commit_loop, daemon=True)
    t.start()
    rc = proc.wait()
    stop_ev.set()
    try:
        vol.commit()
    except Exception:
        pass
    print("subprocess exited with rc:", rc, flush=True)
    return rc


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def s2_run_sft(steps: int = 10000, lr: float = 3e-4, out_dir: str = "/vol/sft2_work") -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/sft_50m.py",
        "--pretrain-dir", "/vol/pretrain_work", "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--scale", "1.0",
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def s2_run_eval(ckpt_dir: str = "/vol/sft2_work", ckpts: str = "fc.pt", quick: int = 1, seed: int = 555) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/eval_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpts", ckpts, "--quick", str(quick), "--seed", str(seed),
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def s2_run_grpo(ckpt: str, out_dir: str = "/vol/rl2_work", steps: int = 300, lr: float = 2e-5) -> int:
    ckpt_dir = os.path.dirname(ckpt)
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/grpo_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpt", ckpt, "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr),
    ])


@app.function(image=image, cpu=4, memory=16384, timeout=24 * 3600, volumes={"/vol": vol})
def s2_driver() -> dict:
    import time, json, os, shutil

    def log(msg):
        print("[s2-driver]", msg, flush=True)

    def checked(call_obj, label: str):
        rc = call_obj.get()
        if rc != 0:
            raise RuntimeError(f"{label} failed with exit code {rc}")
        vol.reload()

    def pick_best(eval_dict):
        def score(k):
            r = eval_dict[k]
            return r["optb_ood_phrasing"]["pct"] + 0.25 * r["optb_id_template"]["pct"]
        valid = [k for k in eval_dict if "optb_ood_phrasing" in eval_dict.get(k, {})]
        if not valid:
            raise RuntimeError(f"No valid optb eval entries in {list(eval_dict.keys())}")
        best = max(valid, key=score)
        return best, {k: round(score(k), 2) for k in valid}

    vol.reload()
    if not os.path.exists("/vol/pretrain_work/base.pt") or not os.path.exists("/vol/pretrain_work/tokenizer.json"):
        raise RuntimeError("Pretrain base.pt or tokenizer.json missing on Volume!")

    # Reuse cached TinyGSM shard + contamination files from earlier partial run to save setup time.
    os.makedirs("/vol/sft2_work", exist_ok=True)
    if os.path.isdir("/vol/sft_work/raw_sft"):
        shutil.copytree("/vol/sft_work/raw_sft", "/vol/sft2_work/raw_sft", dirs_exist_ok=True)
        vol.commit()

    # 1. GPU SFT
    log("Starting clean SFT (10,000 steps, lr=3e-4)...")
    t_sft = time.time()
    checked(s2_run_sft.spawn(steps=10000, lr=3e-4, out_dir="/vol/sft2_work"), "SFT")
    log(f"SFT finished in {(time.time()-t_sft)/60:.1f}m. Running dev eval (seed=555, quick=1)...")

    # 2. SFT dev checkpoint selection
    sft_candidates = [c for c in ["fc.pt", "fc_step2000.pt", "fc_step5000.pt", "fc_step10000.pt"]
                      if os.path.exists(f"/vol/sft2_work/{c}")]
    log(f"Evaluating SFT checkpoints: {sft_candidates}")
    checked(s2_run_eval.spawn(ckpt_dir="/vol/sft2_work", ckpts=",".join(sft_candidates), quick=1, seed=555), "SFT dev eval")
    sft_eval = json.load(open("/vol/sft2_work/eval_seed555_q1.json"))
    sft_best_name, sft_dev_scores = pick_best(sft_eval)
    log(f"Best SFT dev checkpoint: {sft_best_name} (dev scores {sft_dev_scores})")

    os.makedirs("/vol/final2_models/sft_best", exist_ok=True)
    shutil.copy2(f"/vol/sft2_work/{sft_best_name}", "/vol/final2_models/sft_best/fc.pt")
    shutil.copy2("/vol/sft2_work/tokenizer.json", "/vol/final2_models/sft_best/tokenizer.json")
    vol.commit()

    # 3. Single-lineage GRPO from best SFT checkpoint
    log("Starting GRPO (300 steps, fresh procedural training prompts)...")
    t_rl = time.time()
    checked(s2_run_grpo.spawn(ckpt="/vol/final2_models/sft_best/fc.pt", out_dir="/vol/rl2_work",
                              steps=300, lr=2e-5), "GRPO")
    log(f"GRPO finished in {(time.time()-t_rl)/60:.1f}m. Running dev eval on GRPO best-dev vs last...")

    rl_cands = [c for c in ["fc_best_dev.pt", "fc_last.pt"] if os.path.exists(f"/vol/rl2_work/{c}")]
    checked(s2_run_eval.spawn(ckpt_dir="/vol/rl2_work", ckpts=",".join(rl_cands), quick=1, seed=555), "RL dev eval")
    rl_eval_all = json.load(open("/vol/rl2_work/eval_seed555_q1.json"))
    rl_eval = {k: v for k, v in rl_eval_all.items() if k in rl_cands}
    rl_best_name, rl_dev_scores = pick_best(rl_eval)
    log(f"Best RL dev checkpoint: {rl_best_name} (dev scores {rl_dev_scores})")

    os.makedirs("/vol/final2_models/rl_best", exist_ok=True)
    shutil.copy2(f"/vol/rl2_work/{rl_best_name}", "/vol/final2_models/rl_best/fc.pt")
    shutil.copy2("/vol/sft2_work/tokenizer.json", "/vol/final2_models/rl_best/tokenizer.json")
    with open("/vol/final2_models/manifest.json", "w") as f:
        json.dump({"sft_best_src": sft_best_name, "rl_best_src": rl_best_name}, f, indent=2)
    vol.commit()

    # 4. Final untouched test evaluation (seed=999, quick=0) on both sft_best and rl_best
    final_results = {}
    for name in ("sft_best", "rl_best"):
        log(f"Running FULL final test eval (seed=999, quick=0) on {name}...")
        checked(s2_run_eval.spawn(ckpt_dir=f"/vol/final2_models/{name}", ckpts="fc.pt", quick=0, seed=999), f"Final test {name}")
        r = json.load(open(f"/vol/final2_models/{name}/eval_seed999_q0.json"))
        final_results[name] = {"source": f"{name} <- {sft_best_name if name == 'sft_best' else rl_best_name}",
                               "results": r["fc.pt"]}
        with open("/vol/FINAL2_SUMMARY.json", "w") as f:
            json.dump({"sft_dev_eval_seed555": sft_eval, "rl_dev_eval_seed555": rl_eval_all,
                       "final_test_seed999": final_results}, f, indent=2)
        vol.commit()

    summary = json.load(open("/vol/FINAL2_SUMMARY.json"))
    log("ALL STAGES COMPLETE! FINAL2_SUMMARY.json saved on Volume.")
    return summary


@app.local_entrypoint()
def main():
    rc = s2_driver.remote()
    print("s2_driver done", type(rc))
