"""Stage A Modal app (`tinyllmvm-50m-step`): multi-block stepwise SFT curriculum + outcome GRPO.

Uses unique app name and function names, RPC-returned evaluation dicts (no FUSE cache handoff issues),
and reuses TinyGSM parquet cache on `/vol/f32_raw`.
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
    .add_local_file(os.path.join(PUB, "gsm8k_train.jsonl"), remote_path="/root/code/data/gsm8k_train.jsonl")
)

app = modal.App("tinyllmvm-50m-step")
vol = modal.Volume.from_name("tinyllmvm-50m-vol", create_if_missing=True)


def _run_cmd(cmd: list[str], cwd: str = "/root/code", cpu_threads_env: str = "8") -> int:
    import subprocess, threading, os
    env = dict(os.environ, PYTHONPATH="/root/code", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS=cpu_threads_env)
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


@app.function(image=image, gpu=["A10", "L4"], cpu=16, memory=65536, timeout=24 * 3600, volumes={"/vol": vol})
def step_run_sft(steps: int = 110000, lr: float = 2e-4, out_dir: str = "/vol/step_sft_work") -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/sft_50m_step.py",
        "--pretrain-dir", "/vol/pretrain_work", "--init-ckpt", "/vol/f32_sft_work/fc.pt",
        "--out-dir", out_dir, "--raw-dir", "/vol/f32_raw",
        "--steps", str(steps), "--lr", str(lr), "--batch", "64", "--grad-accum", "1",
        "--n-stepwise", "4000000", "--cpu-workers", "12", "--save-every", "20000",
    ], cpu_threads_env="8")


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def step_run_eval(ckpt_dir: str, ckpts: str, mode: str = "dev", seed: int = 999) -> dict:
    import json
    out_tmp = "/tmp/eval_step_out.json"
    if os.path.exists(out_tmp):
        os.remove(out_tmp)
    rc = _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/eval_f32.py",
        "--ckpt-dir", ckpt_dir, "--ckpts", ckpts, "--mode", mode, "--seed", str(seed),
        "--out-json", out_tmp,
    ])
    if rc != 0 or not os.path.exists(out_tmp):
        raise RuntimeError(f"eval subprocess failed rc={rc} for {ckpt_dir}:{ckpts}")
    with open(out_tmp) as f:
        return json.load(f)


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def step_run_grpo(ckpt: str, out_dir: str = "/vol/step_rl_work", steps: int = 450, lr: float = 3e-5) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/grpo_50m_step.py",
        "--ckpt-dir", os.path.dirname(ckpt), "--ckpt", ckpt, "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--group-size", "16",
        "--prompts-per-step", "4", "--oversample", "3", "--temp", "1.0", "--kl-beta", "0.01",
        "--save-every", "50",
    ])


@app.function(image=image, cpu=4, memory=16384, timeout=24 * 3600, volumes={"/vol": vol})
def step_driver() -> dict:
    import time, json

    def log(msg):
        print("[step-driver]", msg, flush=True)

    summary: dict = {}
    log("Starting Stage A stepwise multi-block SFT (110,000 steps, curriculum toward 4+ op traces)...")
    t0 = time.time()
    rc = step_run_sft.spawn(steps=110000, lr=2e-4, out_dir="/vol/step_sft_work").get()
    if rc != 0:
        raise RuntimeError(f"Step SFT failed with rc={rc}")
    log(f"Step SFT finished in {(time.time()-t0)/60:.1f}m. Running dev eval...")

    sft_cands = ["fc.pt", "fc_step20000.pt", "fc_step40000.pt", "fc_step60000.pt", "fc_step80000.pt", "fc_step100000.pt", "fc_last.pt"]
    sft_dev = step_run_eval.spawn(ckpt_dir="/vol/step_sft_work", ckpts=",".join(sft_cands), mode="dev", seed=555).get()
    if not sft_dev:
        raise RuntimeError("Step SFT dev eval returned no checkpoints")
    sft_best_name = max(sft_dev.keys(), key=lambda k: sft_dev[k]["dev_score"])
    log(f"Best step-SFT dev checkpoint: {sft_best_name} (dev {[(k, sft_dev[k]['dev_score'], sft_dev[k]['gsm_holdout']['pct']) for k in sft_dev]})")
    summary["sft_dev"] = sft_dev
    summary["sft_best_name"] = sft_best_name

    log("Starting Stage A outcome GRPO (450 steps, group_size=16, lr=3e-5)...")
    t1 = time.time()
    rc = step_run_grpo.spawn(ckpt=f"/vol/step_sft_work/{sft_best_name}", out_dir="/vol/step_rl_work", steps=450, lr=3e-5).get()
    if rc != 0:
        raise RuntimeError(f"Step GRPO failed with rc={rc}")
    log(f"Step GRPO finished in {(time.time()-t1)/60:.1f}m. Running dev eval on RL checkpoints...")

    rl_dev = step_run_eval.spawn(ckpt_dir="/vol/step_rl_work", ckpts="fc_best_dev.pt,fc_last.pt", mode="dev", seed=555).get()
    if not rl_dev:
        raise RuntimeError("Step RL dev eval returned no checkpoints")
    rl_best_name = max(rl_dev.keys(), key=lambda k: rl_dev[k]["dev_score"])
    log(f"Best step-RL dev checkpoint: {rl_best_name} (dev {[(k, rl_dev[k]['dev_score'], rl_dev[k]['gsm_holdout']['pct']) for k in rl_dev]})")
    summary["rl_dev"] = rl_dev
    summary["rl_best_name"] = rl_best_name

    summary["final_test_seed999"] = {}
    for tag, cdir, ck in (("sft_best", "/vol/step_sft_work", sft_best_name), ("grpo_best", "/vol/step_rl_work", rl_best_name)):
        log(f"Running FULL final test (mode=test, seed=999) on {tag} <- {ck}...")
        r = step_run_eval.spawn(ckpt_dir=cdir, ckpts=ck, mode="test", seed=999).get()
        summary["final_test_seed999"][tag] = r[ck] if ck in r else r
        with open(f"/vol/STEP_SUMMARY_{tag}.json", "w") as f:
            json.dump(summary, f, indent=2)
        try:
            vol.commit()
        except Exception:
            pass

    log("ALL STAGE A STAGES COMPLETE!")
    return summary


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def step2_run_eval(ckpt_dir: str, ckpts: str, mode: str = "dev", seed: int = 999) -> dict:
    import json
    out_tmp = "/tmp/eval_step2_out.json"
    if os.path.exists(out_tmp):
        os.remove(out_tmp)
    rc = _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/eval_f32.py",
        "--ckpt-dir", ckpt_dir, "--ckpts", ckpts, "--mode", mode, "--seed", str(seed),
        "--out-json", out_tmp,
    ])
    if rc != 0 or not os.path.exists(out_tmp):
        raise RuntimeError(f"eval subprocess failed rc={rc} for {ckpt_dir}:{ckpts}")
    with open(out_tmp) as f:
        return json.load(f)


@app.function(image=image, gpu=["A10", "L4"], cpu=8, memory=32768, timeout=24 * 3600, volumes={"/vol": vol})
def step2_run_grpo(ckpt: str, out_dir: str = "/vol/step_rl_work", steps: int = 450, lr: float = 3e-5) -> int:
    return _run_cmd([
        "python3", "-u", "/root/code/gpu_50m/grpo_50m_step.py",
        "--ckpt-dir", os.path.dirname(ckpt), "--ckpt", ckpt, "--out-dir", out_dir,
        "--steps", str(steps), "--lr", str(lr), "--group-size", "16",
        "--prompts-per-step", "4", "--oversample", "3", "--temp", "1.0", "--kl-beta", "0.01",
        "--save-every", "50", "--grad-ckpt", "1",
    ])


@app.function(image=image, cpu=4, memory=16384, timeout=24 * 3600, volumes={"/vol": vol})
def step_rl_driver(sft_ckpt_name: str = "") -> dict:
    import time, json

    def log(msg):
        print("[step-rl-driver]", msg, flush=True)

    summary: dict = {}
    if not sft_ckpt_name:
        log("Running SFT dev eval to select sft_best...")
        sft_cands = ["fc.pt", "fc_step20000.pt", "fc_step40000.pt", "fc_step60000.pt", "fc_step80000.pt", "fc_step100000.pt", "fc_last.pt"]
        sft_dev = step2_run_eval.spawn(ckpt_dir="/vol/step_sft_work", ckpts=",".join(sft_cands), mode="dev", seed=555).get()
        sft_ckpt_name = max(sft_dev.keys(), key=lambda k: sft_dev[k]["dev_score"])
        summary["sft_dev"] = sft_dev
    summary["sft_best_name"] = sft_ckpt_name
    log(f"SFT best checkpoint: {sft_ckpt_name}. Launching checkpointed multi-block GRPO (450 steps)...")

    t1 = time.time()
    rc = step2_run_grpo.spawn(ckpt=f"/vol/step_sft_work/{sft_ckpt_name}", out_dir="/vol/step_rl_work",
                              steps=450, lr=3e-5).get()
    if rc != 0:
        raise RuntimeError(f"Step GRPO failed with rc={rc}")
    log(f"GRPO finished in {(time.time()-t1)/60:.1f}m. Running RL dev eval...")

    rl_dev = step2_run_eval.spawn(ckpt_dir="/vol/step_rl_work", ckpts="fc_best_dev.pt,fc_last.pt", mode="dev", seed=555).get()
    rl_best_name = max(rl_dev.keys(), key=lambda k: rl_dev[k]["dev_score"])
    summary["rl_dev"] = rl_dev
    summary["rl_best_name"] = rl_best_name
    log(f"Best RL dev checkpoint: {rl_best_name} (scores {[(k, rl_dev[k]['dev_score'], rl_dev[k]['gsm_holdout']['pct']) for k in rl_dev]})")

    summary["final_test_seed999"] = {}
    for tag, cdir, ck in (("sft_best", "/vol/step_sft_work", sft_ckpt_name), ("grpo_best", "/vol/step_rl_work", rl_best_name)):
        log(f"Running FULL final test (mode=test, seed=999) on {tag} <- {ck}...")
        r = step2_run_eval.spawn(ckpt_dir=cdir, ckpts=ck, mode="test", seed=999).get()
        summary["final_test_seed999"][tag] = r[ck] if ck in r else r
        with open(f"/vol/STEP2_SUMMARY_{tag}.json", "w") as f:
            json.dump(summary, f, indent=2)
        try:
            vol.commit()
        except Exception:
            pass

    log("ALL STEP RL STAGES COMPLETE!")
    return summary


@app.local_entrypoint()
def main():
    summary = step_driver.remote()
    print("step_driver done:", type(summary))
