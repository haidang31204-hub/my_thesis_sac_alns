"""Export the fine-tuned encoder as a GAT checkpoint (same format, normaliser and z_norm as the original checkpoint),
so sacd.evaluate --mode frozen_gat --gat_checkpoint <dir> can load it. Returns the artifact_id as computed by load_encoder."""
import json
import os
import shutil
import time

import torch

from GAT.checkpoint import file_hash

KEEP = ["encoder_config.json", "graph_schema.json", "feature_normalizer.json", "target_normalizer.json",
        "z_normalizer.json", "action_registry.json", "objective_profile.json", "split_manifest.json",
        "pretraining_metrics.json"]


def export_encoder(encoder, base_dir, out_dir, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    for name in KEEP:
        src = os.path.join(base_dir, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(out_dir, name))
    weights = os.path.join(out_dir, "encoder_state_dict.pt")
    torch.save({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, weights)
    with open(os.path.join(base_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    base_sha = manifest["encoder_sha256"]
    manifest.update(encoder_sha256=file_hash(weights), finetuned_from=os.path.abspath(base_dir),
                    finetuned_from_sha256=base_sha, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    finetune="e2e: critic gradient (docs/gat.md section 8)", **(extra or {}))
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest["encoder_sha256"][:16] + "-" + manifest["normalizer_id"] + "-" + manifest["z_norm_id"][:8]
