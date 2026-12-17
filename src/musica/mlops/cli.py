"""``musica-mlops`` CLI: pipeline, retrain, promote, rollback, versions."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from musica.config import MusicaConfig
from musica.logging import configure_logging
from musica.mlops.pipeline import PROJECT_ROOT, run_pipeline
from musica.mlops.registry import CHAMPION, GUITARSET_MODEL_NAME, ModelRegistry
from musica.observability.logging import configure_json_logging, log_event


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="musica-mlops", description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "musica.toml")
    parser.add_argument("--model-name", default=None, help="Registered model name")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("pipeline", "Raw data -> features -> compare models -> MLflow -> registry"),
        ("retrain", "Retrain from scratch (ignore model cache), promote only if not worse"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--models", nargs="+", default=["cnn", "logreg"])
        p.add_argument("--no-register", action="store_true")
        p.add_argument("--no-promote", action="store_true")
        p.add_argument("--force-promote", action="store_true")

    p = sub.add_parser("promote", help="Set the champion alias on a version")
    p.add_argument("version", type=int)
    p = sub.add_parser("rollback", help="Point champion back to a previous version")
    p.add_argument("--version", type=int, default=None)
    sub.add_parser("versions", help="List registered versions and aliases")
    return parser


def registry_for(args: argparse.Namespace, *, guitarset: bool = False) -> ModelRegistry:
    from musica.mlops.tracking import configure_mlflow

    configure_mlflow()
    name = args.model_name or (GUITARSET_MODEL_NAME if guitarset else None)
    return ModelRegistry(name=name) if name else ModelRegistry()


def run(args: argparse.Namespace) -> int:
    if args.command in {"pipeline", "retrain"}:
        config = MusicaConfig.load(args.config)
        if args.command == "retrain":
            config = config.model_copy(
                update={"training": config.training.model_copy(update={"force_retrain": True})}
            )
        result = run_pipeline(
            config,
            PROJECT_ROOT,
            tuple(args.models),
            register=not args.no_register,
            promote=not args.no_promote,
            force_promote=args.force_promote,
            run_name=args.command,
            registry=registry_for(args, guitarset=config.include_guitarset)
            if not args.no_register
            else None,
        )
        for r in result.candidates:
            m = r["metrics"]
            print(
                f"{r['name']:8s} val_f1={m['val_f1_macro']:.4f} test_f1={m['test_f1_macro']:.4f} "
                f"test_acc={m['test_accuracy']:.4f} overfit_gap={m['overfit_gap']:.4f}"
            )
            if config.include_guitarset:
                print(
                    f"  GuitarSet: val_f1={m['val_guitarset_f1_macro']:.4f}, "
                    f"test_f1={m['test_guitarset_f1_macro']:.4f}, "
                    f"test_acc={m['test_guitarset_accuracy']:.4f}"
                )
        print(f"Best model: {result.best['name']} (run {result.best['run_id']})")
        if result.registered_version is not None:
            state = "promoted to champion" if result.promoted else "not promoted (quality gate)"
            print(f"Registered version: v{result.registered_version} - {state}")
        return 0

    registry = registry_for(args)
    if args.command == "promote":
        registry.promote(args.version, reason="manual promotion")
        print(f"v{args.version} -> @{CHAMPION}")
    elif args.command == "rollback":
        target = registry.rollback(args.version)
        print(f"Rollback: @{CHAMPION} -> v{target}")
    elif args.command == "versions":
        for v in registry.versions():
            aliases = ",".join(v.aliases) or "-"
            print(
                f"v{v.version:<3d} run={v.run_id} aliases={aliases} "
                f"model={v.tags.get('model_name', '?')}"
            )
    return 0


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    configure_json_logging(stream=sys.stderr)
    args = build_parser().parse_args(argv)
    try:
        raise SystemExit(run(args))
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        log_event(
            "mlops",
            "command_failed",
            level=logging.ERROR,
            command=args.command,
            error_type=type(error).__name__,
        )
        print(f"musica-mlops: error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
