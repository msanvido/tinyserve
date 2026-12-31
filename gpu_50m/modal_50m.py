"""Modal GPU runners for tinyllmvm 50M pipeline (pretrain, SFT, eval, mine+GRPO).

Stages run on any free GPU from fallback list ['T4', 'L4', 'A10'] with 24h timeout and a persistent
Modal Volume `tinyllmvm-50m-vol` mounted at `/vol` (committed every 25s in the background).
"""
from __future__ import annotations

import os
import modal

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.1", "pyarrow", "numpy")
    .add_local_dir(os.path.join(ROOT_DIR, "tinyllmvm"), remote_path="/root/code/tinyllmvm")
    .add_local_dir(os.path.join(ROOT_DIR, "gpu_50m"), remote_path="/root/code/gpu_50m")
    .add_local_file(os.path.join(ROOT_DIR, "pretrain", "__init__.py"), remote_path="/root/code/pretrain/__init__.py")
    .add_local_file(os.path.join(ROOT_DIR, "pretrain", "bpe_train.py"), remote_path="/root/code/pretrain/bpe_train.py")
    .add_local_dir(os.path.join(ROOT_DIR, "scripts"), remote_path="/root/code/scripts")
    .add_local_file(os.path.join(ROOT_DIR, "bench.py"), remote_path="/root/code/bench.py")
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


@app.function(image=image, gpu=["T4", "L4", "A10"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_pretrain(total_tokens: int = 600_000_000, micro_batch: int = 32, lr: float = 2e-3) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/pretrain_50m.py",
        "--work-dir", "/vol/pretrain_work",
        "--raw-dir", "/vol/pretrain_raw",
        "--total-tokens", str(total_tokens), "--micro-batch", str(micro_batch), "--lr", str(lr),
    ])


@app.function(image=image, gpu=["T4", "L4", "A10"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_sft(steps: int = 10000, lr: float = 6e-4, scale: float = 1.0, out_dir: str = "/vol/sft_work") -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/sft_50m.py",
        "--pretrain-dir", "/vol/pretrain_work", "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--scale", str(scale),
    ])


@app.function(image=image, gpu=["T4", "L4", "A10"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_eval(ckpt_dir: str = "/vol/sft_work", ckpts: str = "auto", quick: int = 1, seed: int = 555) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/eval_50m.py",
        "--ckpt-dir", ckpt_dir, "--ckpts", ckpts, "--quick", str(quick), "--seed", str(seed),
    ])


@app.function(image=image, gpu=["T4", "L4", "A10"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def run_grpo(ckpt_dir: str = "/vol/sft_work", ckpt: str = "/vol/sft_work/fc_best_dev.pt",
             out_dir: str = "/vol/rl_work", steps: int = 400, lr: float = 1.5e-5) -> int:
    import os
    if not os.path.exists(ckpt):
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

    # 1. Wait for pretrain completion marker (read-only reload while pretrain container runs)
    log("Waiting for pretrain PRETRAIN_COMPLETE on Volume...")
    t0 = time.time()
    while True:
        vol.reload()
        if os.path.exists("/vol/pretrain_work/PRETRAIN_COMPLETE") and os.path.exists("/vol/pretrain_work/base.pt"):
            break
        if time.time() - t0 > 8 * 3600:
            raise TimeoutError("Pretrain did not complete within 8h")
        time.sleep(60)
    log(f"Pretrain complete! Starting SFT at {(time.time()-t0)/60:.1f}m")

    # 2. Run GPU SFT
    run_sft.spawn(steps=10000, lr=6e-4, scale=1.0, out_dir="/vol/sft_work").get()
    vol.reload()
    log("SFT finished. Running dev eval on SFT checkpoints (seed=555)...")

    # 3. Dev eval on SFT checkpoints
    run_eval.spawn(ckpt_dir="/vol/sft_work", ckpts="auto", quick=1, seed=555).get()
    vol.reload()
    sft_eval_path = "/vol/sft_work/eval_seed555_q1.json"
    sft_eval = json.load(open(sft_eval_path))
    def score_entry(r):
        return r["optb_ood_phrasing"]["pct"] + 0.25 * r["optb_id_template"]["pct"]
    sft_best_name = max(sft_eval.keys(), key=lambda k: score_entry(sft_eval[k]))
    log(f"Best SFT dev checkpoint: {sft_best_name} (scores: {[(k, round(score_entry(v), 1)) for k, v in sft_eval.items()]})")

    # 4. GRPO from best SFT dev checkpoint
    run_grpo.spawn(ckpt_dir="/vol/sft_work", ckpt=f"/vol/sft_work/{sft_best_name}",
                   out_dir="/vol/rl_work", steps=400, lr=1.5e-5).get()
    vol.reload()
    log("GRPO finished. Running dev sweep on GRPO checkpoints (seed=555)...")

    # 5. Dev sweep on all GRPO snapshots to pick best RL checkpoint on dev
    rl_ckpts = sorted(f for f in os.listdir("/vol/rl_work") if f.startswith("fc_step") and f.endswith(".pt"))
    rl_ckpt_list = ",".join(rl_ckpts)
    run_eval.spawn(ckpt_dir="/vol/rl_work", ckpts=rl_ckpt_list, quick=1, seed=555).get()
    vol.reload()
    rl_eval = json.load(open("/vol/rl_work/eval_seed555_q1.json"))
    rl_best_name = max(rl_eval.keys(), key=lambda k: score_entry(rl_eval[k]))
    log(f"Best RL dev checkpoint: {rl_best_name} (scores: {[(k, round(score_entry(v), 1)) for k, v in rl_eval.items()]})")

    # 6. Prepare clean single-model dirs for final held-out test evaluation (seed=999)
    vol.reload()
    final_specs = [
        ("sft_best", f"/vol/sft_work/{sft_best_name}"),
        ("rl_best", f"/vol/rl_work/{rl_best_name}"),
        ("rl_last", "/vol/rl_work/fc_last.pt"),
    ]
    for name, src in final_specs:
        d = f"/vol/final_models/{name}"
        os.makedirs(d, exist_ok=True)
        shutil.copy2(src, f"{d}/fc.pt")
        shutil.copy2("/vol/sft_work/tokenizer.json", f"{d}/tokenizer.json")
    with open("/vol/final_models/manifest.json", "w") as f:
        json.dump({"sft_best_src": sft_best_name, "rl_best_src": rl_best_name}, f, indent=2)
    vol.commit()

    final_results = {}
    for name, _ in final_specs:
        log(f"Running FULL final test eval (seed=999, quick=0) on {name}...")
        run_eval.spawn(ckpt_dir=f"/vol/final_models/{name}", ckpts="fc.pt", quick=0, seed=999).get()
        vol.reload()
        r = json.load(open(f"/vol/final_models/{name}/eval_seed999_q0.json"))
        final_results[name] = {"source": dict(final_specs)[name], "results": r["fc.pt"]}

    summary = {
        "sft_best_dev_checkpoint": sft_best_name,
        "sft_dev_eval_seed555": sft_eval,
        "rl_dev_eval_seed555": rl_eval,
        "rl_best_dev_checkpoint": rl_best_name,
        "final_test_seed999": final_results,
    }
    with open("/vol/FINAL_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    log("ALL STAGES COMPLETE! FINAL_SUMMARY.json saved on Volume.")
    return summary


@app.local_entrypoint()
def main(stage: str = "pretrain", total_tokens: int = 600_000_000, micro_batch: int = 32, lr: float = 2e-3,
         steps: int = 10000, scale: float = 1.0, out_dir: str = "/vol/sft_work", sft_out_dir: str = "/vol/sft_work",
         ckpts: str = "auto", quick: int = 1, seed: int = 555, ckpt: str = "", rl_steps: int = 400, rl_lr: float = 1.5e-5):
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
