"""Modal GPU runners for tinyllmvm 50M pipeline (pretrain, SFT, eval, GRPO, orchestrator).

Deployed with `modal deploy gpu_50m/modal_50m.py`. Server-side `.spawn()` calls are used so
laptop sleep/wake never cancels running cloud jobs.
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

app = modal.App("tinyllmvm-50m")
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


@app.function(image=image, gpu=["A10", "L4", "T4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_pretrain(total_tokens: int = 600_000_000, micro_batch: int = 32, lr: float = 2e-3) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/pretrain_50m.py",
        "--work-dir", "/vol/pretrain_work",
        "--raw-dir", "/vol/pretrain_raw",
        "--total-tokens", str(total_tokens), "--micro-batch", str(micro_batch), "--lr", str(lr),
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_sft(steps: int = 10000, lr: float = 3e-4, scale: float = 1.0, out_dir: str = "/vol/sft_work") -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/sft_50m.py",
        "--pretrain-dir", "/vol/pretrain_work", "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--scale", str(scale),
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_eval(ckpt_dir: str = "/vol/sft_work", ckpts: str = "fc.pt", quick: int = 1, seed: int = 555) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/eval_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpts", ckpts, "--quick", str(quick), "--seed", str(seed),
    ])


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_grpo(ckpt_dir: str = "/vol/sft_work", ckpt: str = "", out_dir: str = "/vol/rl_work",
             steps: int = 300, lr: float = 2e-5) -> int:
    import os
    if not ckpt or not os.path.exists(ckpt):
        ckpt = os.path.join(ckpt_dir, "fc.pt")
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/grpo_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpt", ckpt, "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr),
    ])


@app.function(image=image, cpu=4, memory=16384, timeout=24 * 3600, volumes={"/vol": vol})
def orchestrate() -> dict:
    import time, json, os, shutil

    def log(msg):
        print("[orchestrator]", msg, flush=True)

    def pick_best(eval_dict):
        def score(k):
            r = eval_dict[k]
            if "optb_ood_phrasing" not in r:
                return -1e9
            return r["optb_ood_phrasing"]["pct"] + 0.25 * r["optb_id_template"]["pct"]
        valid = [k for k in eval_dict if "optb_ood_phrasing" in eval_dict[k]]
        best = max(valid, key=score)
        return best, {k: round(score(k), 2) for k in valid}

    # 1. Wait for pretrain completion marker on Volume (cheap CPU polling)
    log("Waiting for pretrain PRETRAIN_COMPLETE on Volume...")
    t0 = time.time()
    while True:
        vol.reload()
        if os.path.exists("/vol/pretrain_work/PRETRAIN_COMPLETE") and os.path.exists("/vol/pretrain_work/base.pt"):
            break
        if time.time() - t0 > 12 * 3600:
            raise TimeoutError("Pretrain did not complete within 12h")
        time.sleep(60)
    log(f"Pretrain complete after {(time.time()-t0)/60:.1f}m of waiting. Starting SFT...")

    # 2. GPU SFT
    run_sft.spawn(steps=10000, lr=3e-4, scale=1.0, out_dir="/vol/sft_work").get()
    vol.reload()
    log("SFT finished. Running dev eval on curated SFT checkpoints (seed=555, quick=1)...")

    # 3. Dev eval on 4 diverse SFT checkpoints (final, best-val, mid checkpoints)
    sft_candidates = [c for c in ["fc.pt", "fc_step3000.pt", "fc_step6000.pt", "fc_step10000.pt"]
                      if os.path.exists(f"/vol/sft_work/{c}")]
    if not sft_candidates:
        raise RuntimeError("No SFT checkpoints found in /vol/sft_work")
    run_eval.spawn(ckpt_dir="/vol/sft_work", ckpts=",".join(sft_candidates), quick=1, seed=555).get()
    vol.reload()
    sft_eval = json.load(open("/vol/sft_work/eval_seed555_q1.json"))
    sft_best_name, sft_dev_scores = pick_best(sft_eval)
    log(f"Best SFT dev checkpoint: {sft_best_name} (dev scores {sft_dev_scores})")

    os.makedirs("/vol/final_models/sft_best", exist_ok=True)
    shutil.copy2(f"/vol/sft_work/{sft_best_name}", "/vol/final_models/sft_best/fc.pt")
    shutil.copy2("/vol/sft_work/tokenizer.json", "/vol/final_models/sft_best/tokenizer.json")
    vol.commit()

    # 4. Single-lineage GRPO from best SFT checkpoint (fresh procedural prompts)
    log("Starting GRPO from best SFT checkpoint...")
    run_grpo.spawn(ckpt_dir="/vol/final_models/sft_best", ckpt="/vol/final_models/sft_best/fc.pt",
                   out_dir="/vol/rl_work", steps=300, lr=2e-5).get()
    vol.reload()
    log("GRPO finished. Running dev eval on GRPO best-dev vs last (seed=555, quick=1)...")

    rl_cands = [c for c in ["fc_best_dev.pt", "fc_last.pt"] if os.path.exists(f"/vol/rl_work/{c}")]
    run_eval.spawn(ckpt_dir="/vol/rl_work", ckpts=",".join(rl_cands), quick=1, seed=555).get()
    vol.reload()
    rl_eval_all = json.load(open("/vol/rl_work/eval_seed555_q1.json"))
    rl_eval = {k: v for k, v in rl_eval_all.items() if k in rl_cands}
    rl_best_name, rl_dev_scores = pick_best(rl_eval)
    log(f"Best RL dev checkpoint: {rl_best_name} (dev scores {rl_dev_scores})")

    os.makedirs("/vol/final_models/rl_best", exist_ok=True)
    shutil.copy2(f"/vol/rl_work/{rl_best_name}", "/vol/final_models/rl_best/fc.pt")
    shutil.copy2("/vol/sft_work/tokenizer.json", "/vol/final_models/rl_best/tokenizer.json")
    with open("/vol/final_models/manifest.json", "w") as f:
        json.dump({"sft_best_src": sft_best_name, "rl_best_src": rl_best_name}, f, indent=2)
    vol.commit()

    # 5. Final untouched test evaluation (seed=999, quick=0 — full GSM8K 1319, Option B 500/split)
    final_results = {}
    for name in ("sft_best", "rl_best"):
        log(f"Running FULL final test eval (seed=999, quick=0) on {name}...")
        run_eval.spawn(ckpt_dir=f"/vol/final_models/{name}", ckpts="fc.pt", quick=0, seed=999).get()
        vol.reload()
        r = json.load(open(f"/vol/final_models/{name}/eval_seed999_q0.json"))
        final_results[name] = {"source": f"{name} <- {sft_best_name if name == 'sft_best' else rl_best_name}",
                               "results": r["fc.pt"]}
        with open("/vol/FINAL_SUMMARY.json", "w") as f:
            json.dump({"sft_dev_eval_seed555": sft_eval, "rl_dev_eval_seed555": rl_eval_all,
                       "final_test_seed999": final_results}, f, indent=2)
        vol.commit()

    summary = json.load(open("/vol/FINAL_SUMMARY.json"))
    log("ALL STAGES COMPLETE! FINAL_SUMMARY.json saved on Volume.")
    return summary


@app.local_entrypoint()
def main(stage: str = "pretrain", total_tokens: int = 600_000_000, micro_batch: int = 32, lr: float = 2e-3,
         steps: int = 10000, scale: float = 1.0, out_dir: str = "/vol/sft_work", sft_out_dir: str = "/vol/sft_work",
         ckpts: str = "fc.pt", quick: int = 1, seed: int = 555, ckpt: str = "", rl_steps: int = 300, rl_lr: float = 2e-5):
    if stage == "auto":
        rc = orchestrate.remote()
        print("orchestrate returned", type(rc))
        return
    if stage == "pretrain":
        rc = run_pretrain.remote(total_tokens=total_tokens, micro_batch=micro_batch, lr=lr)
    elif stage == "sft":
        rc = run_sft.remote(steps=steps, lr=lr, scale=scale, out_dir=sft_out_dir)
    elif stage == "eval":
        rc = run_eval.remote(ckpt_dir=sft_out_dir, ckpts=ckpts, quick=quick, seed=seed)
    elif stage == "grpo":
        ck = ckpt or f"{sft_out_dir}/fc_best_dev.pt"
        rc = run_grpo.remote(ckpt_dir=sft_out_dir, ckpt=ck, out_dir=out_dir, steps=rl_steps, lr=rl_lr)
    else:
        raise ValueError(f"unknown stage {stage}")
    if rc != 0:
        raise RuntimeError(f"{stage} exited with rc={rc}")
