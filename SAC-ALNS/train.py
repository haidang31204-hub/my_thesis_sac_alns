"""
Train DSAC cho ALNS.

Hai chế độ:
    standalone  : state = phi (30 chiều với 6 destroy / 3 repair / 4 degree), không dùng GAT
    frozen_gat  : state = [z || phi] (128 + 30 chiều), z từ GAT đã pretrain và đóng băng

Ví dụ (chạy từ thư mục SAC-ALNS):
    python train.py --mode standalone --seed 0
    python train.py --mode standalone --seed 0 --target_entropy_ratio 0.5
    python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_v2 --seed 0
"""
import argparse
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
    return merge_contract(cfg)            # data / actions / objective / search từ config/alns_contract.yaml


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
    print(f"Loaded frozen GAT: {ckpt} (artifact {encoder.artifact_id})")
    return StateBuilder(ActionRegistry.from_config(cfg['actions']), encoder), encoder


def run(args):
    cfg = load_config(args.config)
    if args.instance_dir:
        cfg['data']['instance_dir'] = args.instance_dir
    if args.num_steps:
        cfg['sac']['num_steps'] = args.num_steps
    if args.target_entropy_ratio is not None:
        cfg['sac']['target_entropy_ratio'] = args.target_entropy_ratio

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
    time = datetime.now().strftime("%Y%m%d-%H%M%S")
    te = cfg['sac']['target_entropy_ratio']
    log_dir = os.path.join('logs', args.mode, f'{name}-te{te}-seed{args.seed}-{time}')
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'config_used.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(dict(cfg, mode=args.mode, split=split,
                            gat_checkpoint=args.gat_checkpoint), f, allow_unicode=True)

    agent = SacdAgent(env=env, test_env=test_env, log_dir=log_dir, cuda=args.cuda,
                      seed=args.seed, frozen_encoder=encoder, **cfg['sac'])
    if args.resume:
        agent.load_models(args.resume)
        print(f"Loaded weights from {args.resume} (replay buffer starts empty)")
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
                        help='thư mục model (vd logs/.../model/best) để nạp trọng số')
    parser.add_argument('--target_entropy_ratio', type=float, default=None,
                        help='ghi đè sac.target_entropy_ratio (tune: 0.3 / 0.5 / 0.7 / 0.98)')
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
