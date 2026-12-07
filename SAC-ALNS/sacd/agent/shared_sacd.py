"""
SharedSacdAgent (bản Atari) đã ngừng dùng.

Bản gốc dùng chung lớp Conv2d giữa actor và critic cho ảnh Atari. Với ALNS,
state là vector (phi hoặc [z || phi]) và phần "encoder dùng chung" là Frozen GAT
trong package GAT/, đặt ngoài actor/critic. Dùng sacd.agent.SacdAgent.
"""
raise ImportError("SharedSacdAgent was removed: use sacd.agent.SacdAgent "
                  "with --mode standalone or --mode frozen_gat")
