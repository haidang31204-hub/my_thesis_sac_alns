"""
Nạp / sinh instance và chia split theo instance (không chia theo từng dòng record).

Instance là data dict giống core/vrptwgenerator.py của PPO-ALNS.
"""
import glob
import json
import os
import pickle

import numpy as np


def load_instance_dir(path):
    """Đọc mọi file *.pkl chứa data dict. Trả {instance_id: data}."""
    instances = {}
    for file in sorted(glob.glob(os.path.join(path, "*.pkl"))):
        with open(file, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "time_windows" in data:
            instances[os.path.splitext(os.path.basename(file))[0]] = data
    if not instances:
        raise ValueError(f"No instance dict found in {path}")
    return instances


def generate_instance(dimension, capacity, max_demand, min_window_width,
                      max_window_width, max_travel_time, rng):
    """Instance R-type, cùng quy ước chuẩn hóa với VRPTWGeneratorR."""
    node_coord = rng.uniform(0, 1, size=(dimension, 2))
    node_coord[0] = node_coord[1:].mean(axis=0)
    diff = node_coord[:, None, :] - node_coord[None, :, :]
    edge_weight = np.sqrt((diff * diff).sum(axis=2))
    travel_times = edge_weight / float(max_travel_time)

    demand = rng.integers(1, max_demand, size=dimension).astype(np.float32)
    demand[0] = 0
    demand /= float(capacity)

    service_times = rng.uniform(0.05, 0.1, size=dimension)
    service_times[0] = 0

    time_windows = np.zeros((dimension, 2))
    for i in range(1, dimension):
        start = rng.uniform(0, max_travel_time - max_window_width)
        time_windows[i] = [start, start + rng.uniform(min_window_width, max_window_width)]
    time_windows[0] = [0, max_travel_time]
    time_windows /= float(max_travel_time)

    return {
        "dimension": dimension,
        "capacity": 1.0,
        "num_vehicles": dimension - 1,
        "max_travel_time": 1.0,
        "depot": 0,
        "demand": demand,
        "time_windows": time_windows,
        "service_times": service_times,
        "travel_times": travel_times,
        "node_coord": node_coord,
        "edge_weight": edge_weight,
    }


def generate_instances(cfg, seed):
    rng = np.random.default_rng(seed)
    instances = {}
    for i in range(cfg["num_instances"]):
        instances[f"gen_{i:04d}"] = generate_instance(
            cfg["dimension"], cfg["capacity"], cfg["max_demand"],
            cfg["min_window_width"], cfg["max_window_width"],
            cfg["max_travel_time"], rng)
    return instances


def make_split(instance_ids, ratios, seed):
    """Chia theo instance trước khi thu trajectory. Trả {'train': [...], 'val': [...], 'test': [...]}."""
    ids = sorted(instance_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(ratios["train"] * n))
    n_val = int(round(ratios["val"] * n))
    if n >= 3:
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
    return {
        "train": ids[:n_train],
        "val": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }


def prepare(lib, data, data_cfg):
    """Áp các quy tắc dữ liệu của contract lên một instance thật:
    D20 chia phần khách NPP (split_min_part_m3), D23 giới hạn thời lượng tuyến (max_route_duration),
    D28 gộp lần ghé theo địa chỉ giao (site_key: point_id | null = theo customer_key)."""
    data = lib.split_cartons(data, data_cfg.get("split_min_part_m3"))
    data["max_duration"] = data_cfg.get("max_route_duration")
    data["site_key"] = data_cfg.get("site_key")
    data.pop("_site_group", None)
    return data


def load_or_create_instances(data_cfg):
    if data_cfg.get("pool"):
        # pool.json sinh từ Library thật (alns/vrp/real_instances.py), đơn vị km / phút / m³
        from .real_instances import Library
        lib = Library(data_cfg["library_root"], fit_days=data_cfg.get("pool_fit_days"))
        if not os.path.exists(data_cfg["pool"]):
            size = data_cfg.get("pool_size", {"train": 300, "val": 40})
            print(f"[data] chưa có {data_cfg['pool']}: sinh pool mới "
                  f"({size['train']} train + {size['val']} val + 8 ngày thật làm test)")
            lib.write_pool(data_cfg["pool"], size["train"], size["val"], data_cfg.get("seed", 0))
        instances = lib.load_pool(data_cfg["pool"])
        instances = {k: prepare(lib, v, data_cfg) for k, v in instances.items()}
        source = os.path.abspath(data_cfg["pool"])
    elif data_cfg.get("instance_dir"):
        instances = load_instance_dir(data_cfg["instance_dir"])
        source = os.path.abspath(data_cfg["instance_dir"])
    else:
        instances = generate_instances(data_cfg["generate"], data_cfg["seed"])
        source = "generated:" + json.dumps(data_cfg["generate"], sort_keys=True)
    if data_cfg.get("split_mode") == "prefix":
        # pool sinh bởi alns/vrp/real_instances.py: train_* / val_* / test_* (8 ngày thật chỉ ở test)
        from .real_instances import split_by_prefix
        split = split_by_prefix(list(instances.keys()))
    else:
        split = make_split(list(instances.keys()), data_cfg["split"], data_cfg["seed"])
    return instances, split, source
