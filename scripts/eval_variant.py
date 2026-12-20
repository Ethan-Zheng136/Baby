"""Run one LIBERO-Plus catalogue variant against the B-5k policy server."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))


def main():
    config = json.loads((ROOT / "evaluation/suites.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=config["sizes"])
    parser.add_argument("index", type=int)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.index < config["sizes"][args.suite]:
        parser.error("index is outside the selected suite")
    import plus_eval
    plus_eval.ROOT = ROOT / "experiments/atomic_plus_residual_b_20261207/validation_5k"
    ws = plus_eval.websocket_client_policy.WebsocketClientPolicy("127.0.0.1", args.port)
    expected = json.loads((plus_eval.ROOT / "checkpoint.json").read_bytes())["sha256"]
    metadata = ws.get_server_metadata()
    if metadata["tag"] != expected:
        raise ValueError("Unexpected model checkpoint")
    suite = plus_eval.benchmark.get_benchmark_dict()[args.suite](0)
    if len(suite.tasks) != config["sizes"][args.suite]:
        raise ValueError("LIBERO-Plus suite differs from the evaluated catalogue")
    case = (args.suite, suite, args.index, None, config["limits"][args.suite])
    row = plus_eval.rollout(case, args.index, "b5000", ws)
    if "grad_rgb" in metadata:
        row.update(policy="B-5k + GradRGB", repair_sha256=metadata["grad_rgb"])
        print("GradRGB", metadata["grad_rgb"])
    if args.output:
        args.output.write_text(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps({k: row[k] for k in ("suite","variant","name","steps","success","tag")}))


if __name__ == "__main__":
    main()
