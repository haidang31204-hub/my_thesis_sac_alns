"""
Train DSAC cho ALNS.

Hai chế độ:
    standalone  : state = phi (30 chiều với 6 destroy / 3 repair / 4 degree), không dùng GAT
    frozen_gat  : state = [z || phi] (128 + 30 chiều), z từ GAT đã pretrain và đóng băng

Ví dụ (chạy từ thư mục SAC-ALNS):
    python train.py --mode standalone --seed 0
    python train.py --mode standalone --seed 0 --target_entropy_ratio 0.5
    python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_v2 --seed 0
    python train.py --resume_run logs/standalone/<run>          # chạy tiếp lần train bị ngắt
    python train.py --resume_run logs/standalone/<run> --num_steps 150000   # hoặc kéo dài thêm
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
    if args.resume_run:
        return resume_run(args)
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
        print(f"Nạp trọng số từ {args.resume}: đây là lần train MỚI (bộ đếm từ 0, buffer trống). "
              f"Muốn chạy tiếp lần train bị ngắt thì dùng --resume_run")
    try:
        agent.run()
    finally:
        agent.close()
    print(f"Logs and models: {log_dir}")


def resume_run(args):
    """Chạy tiếp một lần train bị ngắt (docs/dsac.md 10.5): dùng lại ĐÚNG config_used.yaml,
    split, chế độ, seed của lần đó; ghi tiếp vào cùng thư mục log."""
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
            raise ValueError(f"Tập {part} hiện tại khác lần train {log_dir} (pool đã đổi?); "
                             "không chạy tiếp được, hãy train mới")
    state_builder, encoder = build_state_builder(args, cfg)
    env = AlnsEnv(instances, split['train'], cfg['env'], cfg['actions'],
                  cfg['objective'], state_builder, seed=args.seed, search_cfg=cfg['search'],
                  data_cfg=cfg['data'])
    test_env = AlnsEnv(instances, split['val'], cfg['env'], cfg['actions'],
                       cfg['objective'], state_builder, seed=2**31 - 1 - args.seed,
                       sequential=True, search_cfg=cfg['search'], data_cfg=cfg['data'])
    agent = SacdAgent(env=env, test_env=test_env, log_dir=log_dir, cuda=args.cuda,
                      seed=args.seed, frozen_encoder=encoder, **cfg['sac'])
    agent.resume(log_dir)
    if agent.steps >= agent.num_steps:
        print(f"Đã đủ {agent.num_steps} bước; muốn train thêm thì tăng --num_steps")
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
                        help='chỉ nạp trọng số từ một thư mục model rồi train MỚI (bộ đếm từ 0)')
    parser.add_argument('--resume_run', type=str, default=None,
                        help='chạy tiếp lần train bị ngắt: thư mục log của lần đó (logs/<mode>/<run>)')
    parser.add_argument('--target_entropy_ratio', type=float, default=None,
                        help='ghi đè sac.target_entropy_ratio (tune: 0.3 / 0.5 / 0.7 / 0.98)')
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())
