"""Train adaptive-distill or fixed-distill with the single-GPU verl engine."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from ep_loop.config import DEFAULT_CONFIG, assets_status, load_config, validate_training_config
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Defaults to the current main proposal")
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda"])
    parser.add_argument("--show-config", action="store_true", help="Resolve/validate configuration without loading models")
    parser.add_argument("--check-assets", action="store_true", help="Check pinned local model and dataset without starting training")
    parser.add_argument("--resume", type=Path,help="Complete checkpoint directory, including optimizer and per-rank RNG")
    parser.add_argument("--allow-fixed-tau-change", action="store_true",
                        help="Allow a fixed adaptive-distill threshold change when restoring the checkpoint")
    parser.add_argument("--stop-after-updates", type=int,help="Stop at this absolute completed update; retain the configured final target")
    args = parser.parse_args()
    if args.allow_fixed_tau_change and not args.resume:
        parser.error("--allow-fixed-tau-change requires --resume")
    config = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    if args.check_assets or not args.show_config:
        paths = {
            "Model": root / config["model"]["path"],
            "Training data": root / config["data"]["train_path"],
        }
        if args.output:
            paths["Output"] = Path(args.output)
        if args.resume:
            paths["Resume checkpoint"] = args.resume
        for name, path in paths.items():
            resolved = path.resolve()
            shared_root = os.environ.get("RUNNER_MODEL_ROOT") if name == "Model" else None
            shared_model = (shared_root and Path(os.path.abspath(path)).is_relative_to(root / "models")
                            and resolved.is_relative_to(Path(shared_root).resolve()))
            if not (resolved.is_relative_to(root) or shared_model):
                parser.error(f"{name} must be inside {root}: {resolved}")
    config = validate_training_config(config, resume=args.resume)
    if args.show_config or args.check_assets:
        result = assets_status(config, root) if args.check_assets else config
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.check_assets and not result["ready"]:
            raise SystemExit(2)
        return
    if not args.output:
        parser.error("--output is required for training")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("--stop-after-updates must be positive")
    from ep_loop.fastpath.verl_training import train
    train(config, args.output, args.device, args.resume, args.stop_after_updates,
          allow_fixed_tau_change=args.allow_fixed_tau_change)


if __name__ == "__main__":
    main()
