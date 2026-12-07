"""
Contract dùng chung giữa ALNS, GAT và DSAC: data (instance + split),
actions (registry) và objective.

File contract mặc định: config/alns_contract.yaml (chạy từ thư mục SAC-ALNS).
Một file cấu hình khác (GAT/config.yaml, config/sacd.yaml) chỉ cần khai báo
    contract: config/alns_contract.yaml
rồi gọi load_config(path) để có đủ 4 khối data / actions / objective / search.
"""
import yaml

CONTRACT_KEYS = ("data", "actions", "objective", "search")


def read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def merge_contract(cfg):
    """Điền data/actions/objective/search từ file `cfg['contract']`.
    Không cho phép khai báo lại các khối này trong file con, để tránh hai nguồn sự thật."""
    path = cfg.get("contract")
    if path is None:
        missing = [k for k in CONTRACT_KEYS if k not in cfg]
        if missing:
            raise KeyError(f"Config has no 'contract' and misses {missing}")
        return cfg
    contract = read_yaml(path)
    for key in CONTRACT_KEYS:
        if key in cfg:
            raise ValueError(f"'{key}' must be defined only in the contract file {path}")
        if key not in contract:
            raise KeyError(f"Contract file {path} misses '{key}'")
        cfg[key] = contract[key]
    return cfg


def load_config(path):
    return merge_contract(read_yaml(path))
