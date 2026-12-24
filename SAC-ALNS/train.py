"""
Train DSAC cho ALNS.

Two modes:
    standalone  : state = phi (30 dims with 6 destroy / 3 repair / 4 degree), no GAT
    frozen_gat  : state = [z || phi] (128 + 30 dims), z from a pretrained, frozen GAT

Examples (run from the SAC-ALNS folder):
    python train.py --mode standalone --seed 0
    python train.py --mode standalone --seed 0 --target_entropy_ratio 0.5
    python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_v2 --seed 0
    python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_pilot --z_mode delta_ln --seed 0
                                                                # additional Δz + LayerNorm experiment, docs/gat.md section 7
    python train.py --resume_run logs/standalone/<run>          # resume an interrupted run
    python train.py --resume_run logs/standalone/<run> --num_steps 150000   # or extend it
"""
import argparse
import json
import os
from datetime import datetime

import yaml

from alns.vrp.instances import load_or_create_instances
from alns.vrp.actions import ActionRegistry
from alns.vrp.contract import merge_contract
from sacd.env import AlnsEnv
from sacd.state import StateBuilder
from sacd.agent import SacdAgent


def load_config(path):
    with open(path, encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    return merge_contract(cfg)            # data / actions / objective / search from config/alns_contract.yaml


def build_state_builder(args, cfg):
    if args.mode == 'standalone':
        return StateBuilder(ActionRegistry.from_config(cfg['actions'])), None

    from GAT import load_frozen_encoder
    from alns.vrp.outputs import contract_id
    ckpt = args.gat_checkpoint or cfg['gat']['checkpoint']
    if not os.path.isdir(ckpt):
        raise FileNotFoundError(
            f"GAT checkpoint not found: {ckpt}. Run python -m GAT.collect and "
            "python -m GAT.pretrain first, or use --mode standalone.")
    encoder = load_frozen_encoder(
        ckpt,
        expected_registry=ActionRegistry.from_config(cfg['actions']),
        expected_objective=cfg['objective'],
        device=cfg['gat']['device'],
        expected_contract_id=contract_id(cfg))
    z_mode = cfg['gat'].get('z_mode', 'raw')
    print(f"Loaded frozen GAT: {ckpt} (artifact {encoder.artifact_id}), z_mode={z_mode}")
    return StateBuilder(ActionRegistry.from_config(cfg['actions']), encoder, z_mode), encoder


def z_kwargs(cfg, mode):
    """z_mode / z_scale for SacdAgent (standalone is always raw)."""
    if mode == 'standalone':
        return {}
    return dict(z_mode=cfg['gat'].get('z_mode', 'raw'), z_scale=cfg['gat'].get('z_scale'))


def run(args):
    if args.resume_run:
        return resume_run(args)
    cfg = load_config(args.config)
    if args.instance_dir:
        cfg['data']['instance_dir'] = args.instance_dir
    if args.num_steps:
        cfg['sac']['num_steps'] = args.num_steps
    if args.target_entropy_ratio is not None:
        cfg['sac']['target_entropy_ratio'] = args.target_entropy_ratio
    if args.z_mode is not None:
        if args.mode != 'frozen_gat':
            raise SystemExit('--z_mode is only used with --mode frozen_gat')
        cfg['gat']['z_mode'] = args.z_mode

    instances, split, source = load_or_create_instances(cfg['data'])
    print(f"Instances: {source}")
    print(f"Split: train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")

    state_builder, encoder = build_state_builder(args, cfg)

    env = AlnsEnv(instances, split['train'], cfg['env'], cfg['actions'],
                  cfg['objective'], state_builder, seed=args.seed, search_cfg=cfg['search'],
                  data_cfg=cfg['data'])
    test_env = AlnsEnv(instances, split['val'], cfg['env'], cfg['actions'],
                       cfg['objective'], state_builder, seed=2**31 - 1 - args.seed,
                       sequential=True, search_cfg=cfg['search'], data_cfg=cfg['data'])
    print(f"Mode: {args.mode}  obs_dim={env.obs_dim}  num_actions={env.num_actions}")

    name = os.path.splitext(os.path.basename(args.config))[0]
    if args.mode == 'frozen_gat' and cfg['gat'].get('z_mode', 'raw') != 'raw':
        name += f"-z{cfg['gat']['z_mode']}"           # differs from the base run name so sacd.gate_b does not pick it up
    time = datetime.now().strftime("%Y%m%d-%H%M%S")
    te = cfg['sac']['target_entropy_ratio']
    log_dir = os.path.join('logs', args.mode, f'{name}-te{te}-seed{args.seed}-{time}')
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'config_used.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(dict(cfg, mode=args.mode, split=split,
                            gat_checkpoint=args.gat_checkpoint), f, allow_unicode=True)

    agent = SacdAgent(env=env, test_env=test_env, log_dir=log_dir, cuda=args.cuda,
                      seed=args.seed, frozen_encoder=encoder, **cfg['sac'], **z_kwargs(cfg, args.mode))
    if args.resume:
        agent.load_models(args.resume)
        print(f"Loading weights from {args.resume}: this is a NEW run (counters from 0, empty buffer). "
              f"To resume an interrupted run use --resume_run")
    try:
        agent.run()
    finally:
        agent.close()
    print(f"Logs and models: {log_dir}")


def resume_run(args):
    """Resume an interrupted run (docs/dsac.md 10.5): reuse EXACTLY the config_used.yaml,
    split, mode and seed of that run; keep writing to the same log folder."""
    log_dir = args.resume_run.rstrip('/\\')
    with open(os.path.join(log_dir, 'config_used.yaml'), encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    with open(os.path.join(log_dir, 'model', 'final', 'agent_config.json'), encoding='utf-8') as f:
        saved = json.load(f)
    mode = cfg.pop('mode')
    saved_split = cfg.pop('split')
    gat_ckpt = cfg.pop('gat_checkpoint', None)
    args.mode, args.seed = mode, int(saved['seed'])
    args.gat_checkpoint = args.gat_checkpoint or gat_ckpt
    if args.num_steps:
        cfg['sac']['num_steps'] = args.num_steps

    instances, split, source = load_or_create_instances(cfg['data'])
    for part in ('train', 'val'):
        if list(split[part]) != list(saved_split[part]):
            raise ValueError(f"The current {part} set differs from run {log_dir} (pool changed?); "
                             "cannot resume, start a new run")
    state_builder, encoder = build_state_builder(args, cfg)
    env = AlnsEnv(instances, split['train'], cfg['env'], cfg['actions'],
                  cfg['objective'], state_builder, seed=args.seed, search_cfg=cfg['search'],
                  data_cfg=cfg['data'])
    test_env = AlnsEnv(instances, split['val'], cfg['env'], cfg['actions'],
                       cfg['objective'], state_builder, seed=2**31 - 1 - args.seed,
                       sequential=True, search_cfg=cfg['search'], data_cfg=cfg['data'])
    agent = SacdAgent(env=env, test_env=test_env, log_dir=log_dir, cuda=args.cuda,
                      seed=args.seed, frozen_encoder=encoder, **cfg['sac'], **z_kwargs(cfg, mode))
    agent.resume(log_dir)
    if agent.steps >= agent.num_steps:
        print(f"Already at {agent.num_steps} steps; increase --num_steps to train further")
        agent.close()
        return
    try:
        agent.run()
    finally:
        agent.close()
    print(f"Logs and models: {log_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join('config', 'sacd.yaml'))
    parser.add_argument('--mode', choices=['standalone', 'frozen_gat'], default='standalone')
    parser.add_argument('--gat_checkpoint', type=str, default=None)
    parser.add_argument('--instance_dir', type=str, default=None)
    parser.add_argument('--num_steps', type=int, default=None)
    parser.add_argument('--resume', type=str, default=None,
                        help='only load weights from a model folder and start a NEW run (counters from 0)')
    parser.add_argument('--resume_run', type=str, default=None,
                        help='resume an interrupted run: its log folder (logs/<mode>/<run>)')
    parser.add_argument('--target_entropy_ratio', type=float, default=None,
                        help='override sac.target_entropy_ratio (tuning: 0.3 / 0.5 / 0.7 / 0.98)')
    parser.add_argument('--z_mode', choices=['raw', 'delta_ln'], default=None,
                        help='frozen_gat: raw = [z || phi] (default); delta_ln = [z - z0 || phi] + LayerNorm on the z block '
                             '(additional experiment, docs/gat.md section 7)')
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
