"""
Train DSAC + GAT end-to-end (docs/gat.md section 8). Run from the SAC-ALNS folder:

    python -m e2e.train --seed 0 --cuda                          # train, logs in logs/e2e_gat/<run>/
    python -m e2e.train --seed 0 --cuda --batch_size 64 --update_interval 2
    python -m e2e.train --bench --cuda                           # time per update, no training
    python -m e2e.train --resume_run logs/e2e_gat/<run> --cuda   # resume (e.g. after a Colab disconnect)
    python -m e2e.train --log_root /content/drive/MyDrive/e2e_logs ...   # write logs straight to Drive

Evaluation on the 8 real days (after selecting the checkpoint on val) uses sacd.evaluate unchanged:
    python -m sacd.evaluate --mode frozen_gat --gat_checkpoint <run>/model/best_argmax/encoder \
        --checkpoint <run>/model/best_argmax --seeds 5 --name dsac_e2e_s0
"""
import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # Colab: tensorboard pulls in TensorFlow, silence its logs
from datetime import datetime

import numpy as np
import torch
import yaml

from alns.vrp.actions import ActionRegistry
from alns.vrp.contract import merge_contract
from alns.vrp.outputs import contract_id
from GAT.checkpoint import load_encoder
from sacd.env import AlnsEnv
from e2e.agent import E2EAgent
from e2e.data import load_trainval
from e2e.graphs import GraphStore, GraphRefBuilder


def load_config(path):
    with open(path, encoding="utf-8") as f:
        over = yaml.safe_load(f)
    with open(over.pop("base_config"), encoding="utf-8") as f:
        cfg = merge_contract(yaml.safe_load(f))
    for sec, vals in over.items():
        cfg.setdefault(sec, {}).update(vals or {})
    return cfg


def build(args, cfg, log_dir=None):
    reg = ActionRegistry.from_config(cfg["actions"])
    ckpt = cfg["gat"]["checkpoint"]
    encoder, gbuilder, normalizer, artifact_id, z_norm = load_encoder(
        ckpt, expected_registry=reg, expected_objective=cfg["objective"], device="cpu",
        expected_contract_id=contract_id(cfg))
    print(f"Encoder initialised from {ckpt} (artifact {artifact_id})")
    instances, split, source = load_trainval(cfg["data"])   # no real transaction files needed
    store = GraphStore(instances, gbuilder, normalizer, cfg["gat"].get("graph_cache_mb", 2048))
    sb = GraphRefBuilder(reg, store)
    env = AlnsEnv(instances, split["train"], cfg["env"], cfg["actions"], cfg["objective"], sb,
                  seed=args.seed, search_cfg=cfg["search"], data_cfg=cfg["data"])
    test_env = AlnsEnv(instances, split["val"], cfg["env"], cfg["actions"], cfg["objective"], sb,
                       seed=2**31 - 1 - args.seed, sequential=True, search_cfg=cfg["search"], data_cfg=cfg["data"])
    sac = dict(cfg["sac"])
    if sac.pop("use_per", False):
        raise ValueError("e2e does not support PER")
    agent = E2EAgent(env=env, test_env=test_env, log_dir=log_dir, encoder=encoder, z_norm=z_norm,
                     base_ckpt=ckpt, base_artifact_id=artifact_id, cuda=args.cuda, seed=args.seed,
                     encoder_lr=cfg["gat"]["encoder_lr"], z_scale=cfg["gat"]["z_scale"],
                     max_edges_per_chunk=cfg["gat"].get("max_edges_per_chunk", 250000), **sac)
    return agent, split


def bench(args, cfg):
    """Fill the buffer with ~start_steps random steps, then time env steps and learn()."""
    import tempfile
    cfg["sac"].update(num_steps=10**9, eval_interval=10**9)
    agent, _ = build(args, cfg, tempfile.mkdtemp(prefix="e2e_bench_"))
    env, n_fill = agent.env, max(agent.batch_size * 4, 1000)
    state, mask = env.reset()
    t = time.time()
    print(f"[bench] device {agent.device}; filling the buffer with {n_fill} random steps (~1–3 min)...", flush=True)
    for i in range(n_fill):
        if i and i % 200 == 0:
            print(f"[bench]   {i}/{n_fill} steps, {(time.time() - t) / i * 1000:.0f} ms/step", flush=True)
        a = int(np.random.choice(np.flatnonzero(mask)))
        nxt, r, term, trunc, info = env.step(a)
        agent.memory.append(state, a, r, nxt, term, mask, info["mask"], episode_end=term or trunc)
        state, mask = (env.reset() if term or trunc else (nxt, info["mask"]))
    t_env = (time.time() - t) / n_fill
    for _ in range(3):
        agent.learn()                                   # warm-up (CUDA, cache)
    if agent.device.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    n = args.bench_updates
    print(f"[bench] timing {n} learn() calls...", flush=True)
    for _ in range(n):
        agent.learn()
    if agent.device.type == "cuda":
        torch.cuda.synchronize()
    t_up = (time.time() - t) / n
    st = agent.store
    print(f"\n[bench] device {agent.device}, batch {agent.batch_size}, threads {torch.get_num_threads()}")
    print(f"[bench] env step (ALNS + state): {t_env * 1000:.0f} ms;  learn(): {t_up:.2f} s;  "
          f"cache graph hit {st.hits / max(1, st.hits + st.misses):.0%}")
    for ui in (1, 2, 4):
        hours = (100_000 * t_env + 100_000 / ui * t_up) / 3600
        print(f"[bench] 100k steps, update_interval {ui}: ~{hours:.1f} h (excluding 20 val evaluations)")


def run(args):
    cfg = load_config(args.config)
    if args.batch_size:
        cfg["sac"]["batch_size"] = args.batch_size
    if args.update_interval:
        cfg["sac"]["update_interval"] = args.update_interval
    if args.num_steps:
        cfg["sac"]["num_steps"] = args.num_steps
    if args.bench:
        return bench(args, cfg)
    if args.smoke:                                   # exercise every branch (learning, argmax + stochastic eval, saving)
        cfg["sac"].update(num_steps=300, start_steps=100, eval_interval=150, num_eval_episodes=2)
        args.log_root = os.path.join(args.log_root, "smoke")
    s = cfg["sac"]
    name = f"e2e-te{s['target_entropy_ratio']}-bs{s['batch_size']}-ui{s['update_interval']}-seed{args.seed}"
    log_dir = os.path.join(args.log_root, "e2e_gat", f"{name}-{datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(log_dir, exist_ok=True)
    agent, split = build(args, cfg, log_dir)
    with open(os.path.join(log_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg, mode="e2e_gat", seed=args.seed, split=split), f, allow_unicode=True)
    print(f"obs (buffer) {agent.env.obs_dim}, network input {agent.config['obs_dim']}, device {agent.device}")
    try:
        agent.run()
    finally:
        agent.close()
    print(f"Logs and models: {log_dir}")


def resume_run(args):
    log_dir = args.resume_run.rstrip("/\\")
    with open(os.path.join(log_dir, "config_used.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    args.seed = int(cfg.pop("seed"))
    cfg.pop("mode", None)
    old_split = cfg.pop("split")
    if args.num_steps:
        cfg["sac"]["num_steps"] = args.num_steps
    agent, split = build(args, cfg, log_dir)
    for part in ("train", "val"):
        if sorted(split[part]) != sorted(old_split[part]):
            raise ValueError(f"The {part} set differs from run {log_dir} (pool changed?)")
    agent.resume(log_dir)
    try:
        agent.run()
    finally:
        agent.close()
    print(f"Logs and models: {log_dir}")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less GPU memory fragmentation
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join("config", "e2e.yaml"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--num_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--update_interval", type=int, default=None)
    p.add_argument("--threads", type=int, default=None, help="torch.set_num_threads")
    p.add_argument("--log_root", default="logs", help="root log folder (e.g. a folder on Google Drive)")
    p.add_argument("--resume_run", default=None)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--smoke", action="store_true", help="300 steps, 2 evaluations on 2 val instances: check before a long run")
    p.add_argument("--bench_updates", type=int, default=20)
    a = p.parse_args()
    if a.cuda and not torch.cuda.is_available():
        raise SystemExit("--cuda given but no GPU found: Colab → Runtime → Change runtime type → choose a GPU (L4 / T4), then rerun")
    if a.threads:
        torch.set_num_threads(a.threads)
    resume_run(a) if a.resume_run else run(a)
