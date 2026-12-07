"""
Pretrain GAT bằng auxiliary task (Giai đoạn A).

    loss = BCE(feasible) + lambda * Huber(delta / c_delta)   (delta chỉ trên record feasible)

Chọn checkpoint theo validation loss. Optimizer sở hữu encoder + heads;
DSAC không tham gia giai đoạn này.

Chạy (từ thư mục SAC-ALNS, sau khi đã chạy GAT.collect):
    python -m GAT.pretrain --config GAT/config.yaml
"""
import argparse
import copy
import os
import pickle

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from alns.vrp.actions import ActionRegistry
from alns.vrp.contract import load_config
from .dataset import GraphRecordDataset, collate_graphs
from .graph_builder import GraphBuilder
from .heads import AuxHeads, pretrain_loss
from .model import RoutingGATEncoder
from .normalization import FeatureNormalizer
from .checkpoint import save_checkpoint


def delta_scale(records):
    """c_delta = trung bình |delta| của record feasible trên train (cố định sau đó)."""
    d = np.array([abs(r["delta"]) for r in records if r["feasible"] == 1])
    if len(d) == 0:
        return 1.0
    return float(max(d.mean(), 1e-6))


def run_epoch(encoder, heads, loader, c_delta, lam, device, optim=None):
    training = optim is not None
    encoder.train(training)
    heads.train(training)

    total, n = {"loss": 0.0, "feas": 0.0, "reg": 0.0}, 0
    correct, n_feas_rows, abs_err = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            x = batch["x"].to(device)
            e = batch["edge_attr"].to(device)
            m = batch["node_mask"].to(device)
            a = batch["action_id"].to(device)
            y = batch["feasible"].to(device)
            d = batch["delta"].to(device)

            z = encoder(x, e, m)
            logits, pred = heads(z, a)
            loss, feas_loss, reg_loss = pretrain_loss(logits, pred, y, d, c_delta, lam)

            if training:
                optim.zero_grad()
                loss.backward()
                optim.step()

            B = len(y)
            n += B
            total["loss"] += loss.item() * B
            total["feas"] += feas_loss.item() * B
            total["reg"] += reg_loss.item() * B
            correct += ((logits > 0).float() == y).sum().item()
            ok = y.bool()
            if ok.any():
                n_feas_rows += int(ok.sum().item())
                abs_err += (pred[ok] * c_delta - d[ok]).abs().sum().item()

    out = {k: v / max(n, 1) for k, v in total.items()}
    out["feas_accuracy"] = correct / max(n, 1)
    out["delta_mae"] = abs_err / n_feas_rows if n_feas_rows else float("nan")
    out["n_records"] = n
    out["n_feasible"] = n_feas_rows
    return out


def baseline_metrics(train_records, records, c_delta):
    """Bộ dự đoán hằng số để biết task có thông tin hay không."""
    p = np.mean([r["feasible"] for r in train_records])
    y = np.array([r["feasible"] for r in records])
    feas_d = np.array([r["delta"] for r in train_records if r["feasible"] == 1])
    mean_d = feas_d.mean() if len(feas_d) else 0.0
    val_d = np.array([r["delta"] for r in records if r["feasible"] == 1])
    return {
        "constant_feas_accuracy": float(np.mean(y == (p > 0.5))) if len(y) else float("nan"),
        "constant_delta_mae": float(np.abs(val_d - mean_d).mean()) if len(val_d) else float("nan"),
        "train_feasible_rate": float(p),
    }


def pretrain(cfg):
    pcfg = cfg["pretrain"]
    torch.manual_seed(pcfg["seed"])
    np.random.seed(pcfg["seed"])
    device = torch.device(pcfg["device"])

    with open(cfg["collect"]["output"], "rb") as f:
        collected = pickle.load(f)

    registry = ActionRegistry.from_config(collected["meta"]["registry"])
    current = ActionRegistry.from_config(cfg["actions"])
    if registry.registry_id() != current.registry_id():
        raise ValueError("Collected data uses a different action registry than config")

    builder = GraphBuilder(cfg["graph"]["L_ref"], cfg["graph"]["H_ref"])
    train_set = GraphRecordDataset(collected, "train", builder)
    val_set = GraphRecordDataset(collected, "val", builder)
    if len(train_set) == 0 or len(val_set) == 0:
        raise ValueError("Train and val splits must both contain records")

    # normalizer và c_delta fit CHỈ trên train
    normalizer = FeatureNormalizer(cfg["normalizer"]["standardize"]).fit(train_set.raw_graphs())
    train_set.normalizer = normalizer
    val_set.normalizer = normalizer
    c_delta = delta_scale(train_set.records)

    print(f"train records={len(train_set)} val records={len(val_set)} "
          f"actions={registry.num_actions} c_delta={c_delta:.4f}")
    print("baseline (val):", baseline_metrics(train_set.records, val_set.records, c_delta))

    train_loader = DataLoader(train_set, batch_size=pcfg["batch_size"], shuffle=True,
                              collate_fn=collate_graphs)
    val_loader = DataLoader(val_set, batch_size=pcfg["batch_size"], shuffle=False,
                            collate_fn=collate_graphs)

    enc_cfg = dict(cfg["encoder"])
    encoder = RoutingGATEncoder(**enc_cfg).to(device)
    heads = AuxHeads(registry.num_actions, enc_cfg["embedding_dim"],
                     cfg["heads"]["action_dim"]).to(device)
    optim = Adam(list(encoder.parameters()) + list(heads.parameters()),
                 lr=pcfg["lr"], weight_decay=pcfg["weight_decay"])

    best_val, best_state, history = float("inf"), None, []
    for epoch in range(1, pcfg["epochs"] + 1):
        tr = run_epoch(encoder, heads, train_loader, c_delta, pcfg["lambda_delta"], device, optim)
        va = run_epoch(encoder, heads, val_loader, c_delta, pcfg["lambda_delta"], device)
        history.append({"epoch": epoch, "train": tr, "val": va})
        print(f"Epoch {epoch:<3} train loss {tr['loss']:.4f} | val loss {va['loss']:.4f} "
              f"feas_acc {va['feas_accuracy']:.3f} delta_mae {va['delta_mae']:.4f}")
        if va["loss"] < best_val:                      # quy tắc chọn: val loss nhỏ nhất
            best_val = va["loss"]
            best_state = (epoch, copy.deepcopy(encoder.state_dict()))

    best_epoch, state_dict = best_state
    encoder.load_state_dict(state_dict)
    metrics = {
        "selection_rule": "min validation total loss",
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "baseline_val": baseline_metrics(train_set.records, val_set.records, c_delta),
        "history": history,
    }
    manifest = save_checkpoint(
        pcfg["checkpoint_dir"], encoder, enc_cfg, cfg["graph"], normalizer, c_delta,
        registry, collected["meta"]["objective"], collected["meta"]["split"], metrics,
        extra={"data_file": os.path.abspath(cfg["collect"]["output"]),
               "instance_source": collected["meta"]["instance_source"],
               "seed": pcfg["seed"]})
    print(f"Saved checkpoint (epoch {best_epoch}) -> {pcfg['checkpoint_dir']}")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join("GAT", "config.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    pretrain(cfg)


if __name__ == "__main__":
    main()
