"""Run synthetic classical ALNS and persist complete traces and provenance."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from alns.vrp.solution import Policy, Route, Solution, load_instance
from alns import Config
from alns.vrp.runner import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"Data"/"synthetic_v03")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"results"/"baseline_v03")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent/"config"/"baseline_v03.json")
    args = parser.parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    policy = Policy(**raw["policy"])
    settings = raw["search"] | {"iterations": args.iterations}
    cfg = Config(**settings)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], {}
    files = sorted(args.data.glob("*.json"))
    files = [p for p in files if p.name != "splits.json"]
    if not files:
        raise ValueError("No instance JSON files found")
    for path in files:
        instance = load_instance(path)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        raw_instance = json.loads(path.read_text(encoding="utf-8"))
        reference = raw_instance.get("reference_routes")
        initial = Solution(tuple(Route(i, tuple(r)) for i, r in enumerate(reference))) if reference else None
        for seed in args.seeds:
            result = run(instance, policy, cfg, seed, initial)
            result["input_sha256"] = hashes[path.name]
            result["algorithm"] = "classical roulette-wheel ALNS; no GAT/SAC"
            target = args.output/f"{instance.instance_id}_seed{seed}.json"
            target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            rows.append({"instance": instance.instance_id, "seed": seed,
                         "initial_objective": result["initial"]["objective"],
                         "best_objective": result["best"]["objective"],
                         "vehicles": result["best"]["vehicles"], "distance": result["best"]["distance"],
                         "overtime": result["best"]["overtime"], "valid": result["best"]["valid"],
                         "failures": sum(r["failed"] for r in result["iterations"]),
                         "iterations": len(result["iterations"]), "runtime_seconds": result["runtime_seconds"]})
    with (args.output/"summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources = list((Path(__file__).parent/"alns").rglob("*.py"))+[Path(__file__), args.config]
    manifest = {"python": platform.python_version(), "command": sys.argv,
                "policy": asdict(policy), "config": asdict(cfg), "inputs_sha256": hashes,
                "source_sha256": {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "limitation": "Synthetic smoke runs only; no empirical comparison or trained model claim"}
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
