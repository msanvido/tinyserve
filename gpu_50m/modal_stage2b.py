"""Isolated Stage 2b/3b Modal app: paraphrase-rich SFT round 2 + paraphrase GRPO round 2.

Separate app name (`tinyllmvm-50m-s2b`) and unique function names so it runs concurrently with
(and never touches or redeploys) the ongoing `tinyllmvm-50m-s2` GRPO run.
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

app = modal.App("tinyllmvm-50m-s2b")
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
def s2b_run_sft(init_ckpt: str, out_dir: str = "/vol/sft3_work", steps: int = 8000, lr: float = 1.5e-4) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/sft_50m_v2.py",
        "--pretrain-dir", "/vol/pretrain_work", "--init-ckpt", init_ckpt, "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--scale", "1.0",
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def s2b_run_eval(ckpt_dir: str, ckpts: str, quick: int = 1, seed: int = 555) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/eval_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpts", ckpts, "--quick", str(quick), "--seed", str(seed),
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def s2b_run_grpo(ckpt: str, out_dir: str = "/vol/rl3_work", steps: int = 300, lr: float = 2e-5) -> int:
    ckpt_dir = os.path.dirname(ckpt)
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/grpo_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpt", ckpt, "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--pool-type", "para", "--save-every", "50",
    ])


@app.function(image=image, cpu=4, memory=16384, timeout=24 * 3600, volumes={"/vol": vol})
def s2b_driver() -> dict:
    import time, json, os, shutil

    def log(msg):
        print("[s2b-driver]", msg, flush=True)

    def checked(call_obj, label: str):
        rc = call_obj.get()
        if rc != 0:
            raise RuntimeError(f"{label} failed with exit code {rc}")
        vol.reload()

    def dev_score(r):
        pb = r.get("optb_ood_phrasing_b", {"pct": 0.0})["pct"]
        op = r["optb_ood_phrasing"]["pct"]
        idt = r["optb_id_template"]["pct"]
        return 0.5 * op + 0.5 * pb + 0.25 * idt

    def pick_best(eval_dict):
        valid = [k for k in eval_dict if "optb_ood_phrasing" in eval_dict.get(k, {})]
        if not valid:
            raise RuntimeError(f"No valid optb eval entries in {list(eval_dict.keys())}")
        best = max(valid, key=lambda k: dev_score(eval_dict[k]))
        return best, {k: round(dev_score(eval_dict[k]), 2) for k in valid}

    vol.reload()
    init_sft1 = "/vol/sft2_work/fc_step5000.pt"
    if not os.path.exists(init_sft1):
        raise RuntimeError(f"Init SFT1 checkpoint missing: {init_sft1}")

    os.makedirs("/vol/sft3_work", exist_ok=True)
    src_raw = "/vol/sft2_work/raw_sft" if os.path.isdir("/vol/sft2_work/raw_sft") else "/vol/sft_work/raw_sft"
    if os.path.isdir(src_raw):
        shutil.copytree(src_raw, "/vol/sft3_work/raw_sft", dirs_exist_ok=True)
        vol.commit()

    log("Starting paraphrase-rich SFT round 2 (8,000 steps, lr=1.5e-4)...")
    t0 = time.time()
    checked(s2b_run_sft.spawn(init_ckpt=init_sft1, out_dir="/vol/sft3_work", steps=8000, lr=1.5e-4), "SFT2")
    log(f"SFT2 finished in {(time.time()-t0)/60:.1f}m. Running dev eval (seed=555, quick=1)...")

    sft_cands = [c for c in ["fc.pt", "fc_step2000.pt", "fc_step5000.pt", "fc_step8000.pt"]
                 if os.path.exists(f"/vol/sft3_work/{c}")]
    log(f"Evaluating SFT2 checkpoints: {sft_cands}")
    checked(s2b_run_eval.spawn(ckpt_dir="/vol/sft3_work", ckpts=",".join(sft_cands), quick=1, seed=555), "SFT2 dev eval")
    sft_eval = json.load(open("/vol/sft3_work/eval_seed555_q1.json"))
    sft_best_name, sft_scores = pick_best(sft_eval)
    log(f"Best SFT2 dev checkpoint: {sft_best_name} (scores {sft_scores})")

    os.makedirs("/vol/final2b_models/sft2_best", exist_ok=True)
    shutil.copy2(f"/vol/sft3_work/{sft_best_name}", "/vol/final2b_models/sft2_best/fc.pt")
    shutil.copy2("/vol/sft3_work/tokenizer.json", "/vol/final2b_models/sft2_best/tokenizer.json")
    vol.commit()

    log("Starting paraphrase-pool GRPO round 2 (300 steps, lr=2e-5)...")
    t1 = time.time()
    checked(s2b_run_grpo.spawn(ckpt="/vol/final2b_models/sft2_best/fc.pt", out_dir="/vol/rl3_work",
                               steps=300, lr=2e-5), "GRPO2")
    log(f"GRPO2 finished in {(time.time()-t1)/60:.1f}m. Running dev eval...")

    rl_cands = [c for c in ["fc_best_dev.pt", "fc_last.pt"] if os.path.exists(f"/vol/rl3_work/{c}")]
    checked(s2b_run_eval.spawn(ckpt_dir="/vol/rl3_work", ckpts=",".join(rl_cands), quick=1, seed=555), "GRPO2 dev eval")
    rl_eval_all = json.load(open("/vol/rl3_work/eval_seed555_q1.json"))
    rl_eval = {k: v for k, v in rl_eval_all.items() if k in rl_cands}
    rl_best_name, rl_scores = pick_best(rl_eval)
    log(f"Best GRPO2 dev checkpoint: {rl_best_name} (scores {rl_scores})")

    os.makedirs("/vol/final2b_models/grpo2_best", exist_ok=True)
    shutil.copy2(f"/vol/rl3_work/{rl_best_name}", "/vol/final2b_models/grpo2_best/fc.pt")
    shutil.copy2("/vol/sft3_work/tokenizer.json", "/vol/final2b_models/grpo2_best/tokenizer.json")
    with open("/vol/final2b_models/manifest.json", "w") as f:
        json.dump({"sft2_best_src": sft_best_name, "grpo2_best_src": rl_best_name}, f, indent=2)
    vol.commit()

    final_results = {}
    for name in ("sft2_best", "grpo2_best"):
        log(f"Running FULL final test eval (seed=999, quick=0) on {name}...")
        checked(s2b_run_eval.spawn(ckpt_dir=f"/vol/final2b_models/{name}", ckpts="fc.pt", quick=0, seed=999),
                f"Final test {name}")
        r = json.load(open(f"/vol/final2b_models/{name}/eval_seed999_q0.json"))
        src = sft_best_name if name == "sft2_best" else rl_best_name
        final_results[name] = {"source": f"{name} <- {src}", "results": r["fc.pt"]}
        with open("/vol/FINAL_S2B_SUMMARY.json", "w") as f:
            json.dump({"sft2_dev_eval_seed555": sft_eval, "grpo2_dev_eval_seed555": rl_eval_all,
                       "final_test_seed999": final_results}, f, indent=2)
        vol.commit()

    log("ALL S2B STAGES COMPLETE! FINAL_S2B_SUMMARY.json saved on Volume.")
    return json.load(open("/vol/FINAL_S2B_SUMMARY.json"))


@app.local_entrypoint()
def main():
    rc = s2b_driver.remote()
    print("s2b_driver done", type(rc))
