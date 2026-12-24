"""
Contract shared by ALNS, GAT and DSAC: data (instance + split),
actions (registry) and objective.

Default contract file: config/alns_contract.yaml (run from the SAC-ALNS folder).
Other config files (GAT/config.yaml, config/sacd.yaml) only need to declare
    contract: config/alns_contract.yaml
and call load_config(path) to get the data / actions / objective / search blocks.
"""
import yaml

CONTRACT_KEYS = ("data", "actions", "objective", "search")


def read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def merge_contract(cfg):
    """Fill data/actions/objective/search from the file `cfg['contract']`.
    Child files may not redefine these blocks, so there is a single source of truth."""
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
