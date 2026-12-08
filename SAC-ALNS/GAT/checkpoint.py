"""
Lưu / nạp checkpoint GAT và đóng băng encoder cho DSAC (Giai đoạn B).

Cấu trúc thư mục checkpoint:
    encoder_state_dict.pt   encoder_config.json   graph_schema.json
    feature_normalizer.json target_normalizer.json action_registry.json
    objective_profile.json  split_manifest.json   pretraining_metrics.json
    z_normalizer.json       manifest.json
manifest có contract_id (alns.vrp.outputs.contract_id: registry, objective, cap D23, chia phần D20,
site D28, ngày fit pool D31); loader từ chối checkpoint làm với contract khác.

Cách dùng trong sacd (ví dụ):
    from GAT import load_frozen_encoder
    encoder = load_frozen_encoder("GAT/checkpoints/gat_v2", expected_contract_id=contract_id(cfg))
    z = encoder.embed(data, state)          # numpy float32 [128], đã chuẩn hóa theo z_normalizer
    obs = np.concatenate([z, phi])
"""
import hashlib
import json
import os
import platform
import time

import numpy as np
import torch
import torch.nn as nn

from .graph_builder import GraphBuilder
from .model import RoutingGATEncoder
from .normalization import FeatureNormalizer
from .dataset import collate_graphs
from .schema import schema_dict, SCHEMA_ID

STATUS_PRETRAINED = "PRETRAINED_AUXILIARY_ENCODER"


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def z_norm_id(z_norm):
    text = json.dumps(z_norm, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def save_checkpoint(save_dir, encoder, encoder_cfg, graph_cfg, normalizer,
                    target_scale, registry, objective_cfg, split, metrics,
                    contract, z_norm, extra=None):
    """contract: chuỗi contract_id lúc thu dữ liệu; z_norm: {"mean": [...], "std": [...]} của z
    trên state train (docs/gat_suggest.md mục 8)."""
    os.makedirs(save_dir, exist_ok=True)
    weights = os.path.join(save_dir, "encoder_state_dict.pt")
    torch.save(encoder.state_dict(), weights)

    _write_json(os.path.join(save_dir, "encoder_config.json"), encoder_cfg)
    _write_json(os.path.join(save_dir, "graph_schema.json"),
                dict(schema_dict(), L_ref=graph_cfg["L_ref"], H_ref=graph_cfg["H_ref"],
                     knn_k=graph_cfg["knn_k"], overtime_after=graph_cfg["overtime_after"]))
    _write_json(os.path.join(save_dir, "feature_normalizer.json"), normalizer.to_dict())
    _write_json(os.path.join(save_dir, "target_normalizer.json"),
                {"delta_scale": float(target_scale), "delta_target": "relative: (F(S_t) - F(S')) / F(S_t)"})
    _write_json(os.path.join(save_dir, "z_normalizer.json"), z_norm)
    _write_json(os.path.join(save_dir, "action_registry.json"),
                dict(registry.to_dict(), registry_id=registry.registry_id()))
    _write_json(os.path.join(save_dir, "objective_profile.json"), objective_cfg)
    _write_json(os.path.join(save_dir, "split_manifest.json"), split)
    _write_json(os.path.join(save_dir, "pretraining_metrics.json"), metrics)

    manifest = {
        "status": STATUS_PRETRAINED,
        "schema_id": SCHEMA_ID,
        "encoder_sha256": file_hash(weights),
        "normalizer_id": normalizer.normalizer_id(),
        "registry_id": registry.registry_id(),
        "contract_id": contract,
        "z_norm_id": z_norm_id(z_norm),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    if extra:
        manifest.update(extra)
    _write_json(os.path.join(save_dir, "manifest.json"), manifest)
    return manifest


def load_encoder(ckpt_dir, expected_registry=None, expected_objective=None,
                 device="cpu", expected_contract_id=None):
    """Nạp encoder + builder + normalizer + z_norm. Từ chối khi metadata không khớp."""
    manifest = _read_json(os.path.join(ckpt_dir, "manifest.json"))
    if manifest.get("status") != STATUS_PRETRAINED:
        raise ValueError("Checkpoint is not a recorded pretrained encoder")
    if expected_contract_id is not None and manifest.get("contract_id") != expected_contract_id:
        raise ValueError(f"Contract mismatch: checkpoint '{manifest.get('contract_id')}' "
                         f"vs current '{expected_contract_id}' (collect + pretrain lại)")

    schema = _read_json(os.path.join(ckpt_dir, "graph_schema.json"))
    current = schema_dict()
    for key in ["schema_id", "node_features", "edge_features", "edge_layout", "topology"]:
        if schema[key] != current[key]:
            raise ValueError(f"Graph schema mismatch on '{key}'")

    weights = os.path.join(ckpt_dir, "encoder_state_dict.pt")
    if file_hash(weights) != manifest["encoder_sha256"]:
        raise ValueError("Encoder weights hash does not match manifest")

    normalizer = FeatureNormalizer.from_dict(
        _read_json(os.path.join(ckpt_dir, "feature_normalizer.json")))
    if normalizer.normalizer_id() != manifest["normalizer_id"]:
        raise ValueError("Normalizer does not match manifest")

    registry = _read_json(os.path.join(ckpt_dir, "action_registry.json"))
    if expected_registry is not None and registry["registry_id"] != expected_registry.registry_id():
        raise ValueError("Action registry of checkpoint differs from current registry")

    objective_cfg = _read_json(os.path.join(ckpt_dir, "objective_profile.json"))
    if expected_objective is not None:
        # so mọi trọng số của objective (docs/alns.md: split, distance, overtime,
        # overtime_after, gamma); checkpoint làm với objective cũ (có 'vehicle') bị từ chối
        if objective_cfg.get("id") != expected_objective.get("id"):
            raise ValueError(f"Objective profile mismatch: checkpoint '{objective_cfg.get('id')}' "
                             f"vs config '{expected_objective.get('id')}'")
        for key, val in expected_objective.items():
            if key == "id":
                continue
            if key not in objective_cfg or float(objective_cfg[key]) != float(val):
                raise ValueError(f"Objective profile mismatch on '{key}'")

    enc_cfg = _read_json(os.path.join(ckpt_dir, "encoder_config.json"))
    encoder = RoutingGATEncoder(**enc_cfg)
    encoder.load_state_dict(torch.load(weights, map_location=device), strict=True)
    encoder.to(device)

    z_norm = _read_json(os.path.join(ckpt_dir, "z_normalizer.json"))
    if z_norm_id(z_norm) != manifest["z_norm_id"]:
        raise ValueError("z normalizer does not match manifest")

    builder = GraphBuilder(schema["L_ref"], schema["H_ref"], schema["knn_k"],
                           schema["overtime_after"])
    artifact_id = (manifest["encoder_sha256"][:16] + "-" + manifest["normalizer_id"]
                   + "-" + manifest["z_norm_id"][:8])
    return encoder, builder, normalizer, artifact_id, z_norm


class FrozenGraphEncoder(nn.Module):
    """Encoder đã pretrain, đóng băng: không gradient, luôn eval, không nằm trong optimizer SAC.

    z được chuẩn hóa (z - mean) / std bằng thống kê của state train lưu trong checkpoint, để z cùng
    thang với phi (phi trong [0, 1]; policy / critic không có lớp chuẩn hóa đầu vào).
    Cache: giữ z của nghiệm gần nhất. Vòng bị từ chối / repair thất bại không đổi incumbent, nên
    không embed lại (docs/gat_suggest.md mục 3); kết quả giống hệt khi không cache."""

    def __init__(self, encoder, builder, normalizer, artifact_id, device="cpu", z_norm=None):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        for p in self.encoder.parameters():
            p.grad = None
        self.builder = builder
        self.normalizer = normalizer
        self.artifact_id = artifact_id
        self.embedding_dim = encoder.embedding_dim
        self.device = device
        dim = self.embedding_dim
        z_norm = z_norm or {"mean": [0.0] * dim, "std": [1.0] * dim}
        self.z_mean = np.asarray(z_norm["mean"], dtype=np.float32)
        self.z_std = np.maximum(np.asarray(z_norm["std"], dtype=np.float32), 1e-6)
        self._cache_key = None
        self._cache_z = None
        self.n_embed = 0            # số lần chạy encoder thật (để đo hiệu quả cache)
        self.n_calls = 0
        super().train(False)

    def train(self, mode=True):
        # parent gọi .train() cũng không bật lại train mode (dropout) của encoder
        return super().train(False)

    @torch.no_grad()
    def raw_embed(self, data, routes, schedule=None):
        """z chưa chuẩn hóa (dùng khi tính z_norm lúc pretrain)."""
        self.encoder.eval()
        g = self.normalizer.transform(self.builder.build(data, routes, schedule))
        b = collate_graphs([g])
        z = self.encoder(b["x"].to(self.device), b["edge_index"].to(self.device),
                         b["edge_attr"].to(self.device), b["batch"].to(self.device),
                         b["depot"].to(self.device))
        return z[0].cpu().numpy().astype(np.float32)

    def embed_routes(self, data, routes, schedule=None):
        self.n_calls += 1
        key = (id(data), tuple(tuple(r) for r in routes))
        if key != self._cache_key:
            z = self.raw_embed(data, routes, schedule)
            self._cache_z = ((z - self.z_mean) / self.z_std).astype(np.float32)
            self._cache_key = key
            self.n_embed += 1
        return self._cache_z.copy()

    def embed(self, data, state, schedule=None):
        """z_t cho nghiệm hoàn chỉnh `state` (alns.vrp.CvrptwState). schedule chỉ dùng khi phải embed."""
        return self.embed_routes(data, state.routes, schedule)


def load_frozen_encoder(ckpt_dir, expected_registry=None, expected_objective=None,
                        device="cpu", expected_contract_id=None):
    encoder, builder, normalizer, artifact_id, z_norm = load_encoder(
        ckpt_dir, expected_registry, expected_objective, device, expected_contract_id)
    return FrozenGraphEncoder(encoder, builder, normalizer, artifact_id, device, z_norm)


def assert_encoder_excluded(frozen_encoder, optimizers):
    """Gọi trong sacd sau khi tạo optimizer: tham số GAT không được nằm trong optimizer SAC."""
    enc_ids = {id(p) for p in frozen_encoder.parameters()}
    opt_ids = {id(p) for opt in optimizers for g in opt.param_groups for p in g["params"]}
    assert enc_ids.isdisjoint(opt_ids), "GAT parameters must not be in SAC optimizers"
