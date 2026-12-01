"""Dispatch the Musica command line."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from musica.cli.commands import (
    run_augment_noise,
    run_augment_realistic,
    run_augment_transpose,
    run_build_manifest,
    run_download_assets,
    run_download_noises,
    run_download_soundfont,
    run_drift_command,
    run_generate_midi,
    run_generate_wav,
    run_setup_env,
)
from musica.cli.parser import build_parser
from musica.config import MusicaConfig

CommandHandler = Callable[[argparse.Namespace, MusicaConfig], None]

COMMAND_HANDLERS: dict[str, CommandHandler] = {
    "setup-env": run_setup_env,
    "generate-midi": run_generate_midi,
    "generate-wav": run_generate_wav,
    "download-noises": run_download_noises,
    "download-soundfont": run_download_soundfont,
    "download-assets": run_download_assets,
    "augment-noise": run_augment_noise,
    "augment-realistic": run_augment_realistic,
    "augment-transpose": run_augment_transpose,
    "build-manifest": run_build_manifest,
    "drift": run_drift_command,
}


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = args.config
    handler = COMMAND_HANDLERS[args.command]

    try:
        handler(args, config)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(f"musica: error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
