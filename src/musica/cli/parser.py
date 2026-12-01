"""Argument parsing and defaults for the Musica command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from musica.augmentation.noise import parse_float_list
from musica.cli.commands import DEFAULT_SOUNDFONT_URL
from musica.config import MusicaConfig
from musica.drift.simulation import SCENARIOS as DRIFT_SCENARIOS


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def parse_durations(value: str) -> tuple[float, ...]:
    try:
        durations = parse_float_list(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if any(duration <= 0 for duration in durations):
        raise argparse.ArgumentTypeError("durations must be positive")
    return durations


def parse_snrs(value: str) -> tuple[float, ...]:
    try:
        return parse_float_list(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def parse_sample_rates(value: str) -> tuple[int, ...]:
    try:
        sample_rates = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample rates must be integers") from error
    if not sample_rates:
        raise argparse.ArgumentTypeError("at least one sample rate is required")
    if any(sample_rate < 8000 for sample_rate in sample_rates):
        raise argparse.ArgumentTypeError("sample rates must be at least 8000 Hz")
    return sample_rates


def parse_int_list(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("values must be integers") from error
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def parse_str_list(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("at least one value is required")
    return values


def add_dataset_variation_args(parser: argparse.ArgumentParser, config: MusicaConfig) -> None:
    parser.add_argument(
        "--duration",
        type=positive_float,
        default=config.chord_duration,
        help="Chord duration in seconds.",
    )
    parser.add_argument(
        "--durations",
        type=parse_durations,
        help=(
            "Comma-separated chord durations in seconds for dataset variation "
            "(example: 1.0,1.5,2.0). Overrides --duration."
        ),
    )
    parser.add_argument(
        "--repetitions",
        type=positive_int,
        default=config.repetitions,
        help="Number of reproducible humanized takes per chord variation.",
    )
    parser.add_argument(
        "--max-files",
        type=positive_int,
        help="Limit the number of generated files for smoke tests.",
    )


def add_humanization_args(parser: argparse.ArgumentParser, config: MusicaConfig) -> None:
    parser.add_argument(
        "--no-humanize",
        action="store_false",
        dest="humanize",
        default=config.humanize,
        help="Generate exact block chords without timing, velocity, or voicing variation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.seed,
        help="Seed used for reproducible humanized voicings.",
    )
    parser.add_argument(
        "--humanize-onset-ms",
        type=float,
        default=config.humanize_onset_ms,
        help="Maximum random note onset offset in milliseconds.",
    )
    parser.add_argument(
        "--velocity-jitter",
        type=int,
        default=config.velocity_jitter,
        help="Maximum per-note velocity variation around the requested velocity.",
    )


def build_parser(config: MusicaConfig | None = None) -> argparse.ArgumentParser:
    config = config or MusicaConfig.load()
    parser = argparse.ArgumentParser(prog="musica")
    parser.set_defaults(config=config)
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_setup_and_generation(subparsers, config)
    _add_downloads(subparsers, config)
    _add_augmentations_and_manifest(subparsers, config)
    _add_drift(subparsers)
    return parser


def _add_setup_and_generation(subparsers: argparse._SubParsersAction, config: MusicaConfig) -> None:
    setup_env_parser = subparsers.add_parser(
        "setup-env",
        help="Run reproducible setup steps, skipping steps that are already done.",
    )
    setup_env_parser.set_defaults(download_assets=True, generate_audio=True)
    setup_env_parser.add_argument(
        "--platform",
        choices=("auto", "macos", "linux", "windows"),
        default="auto",
        help="Target platform for FluidSynth install instructions.",
    )
    setup_env_parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Only print the setup plan and detected state.",
    )
    setup_env_parser.add_argument(
        "--download-assets",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup_env_parser.add_argument(
        "--skip-assets",
        action="store_false",
        dest="download_assets",
        help="Skip SoundFont and noise WAV asset setup.",
    )
    setup_env_parser.add_argument(
        "--overwrite-assets",
        action="store_true",
        help="Redownload assets that already exist.",
    )
    setup_env_parser.add_argument(
        "--generate-audio",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    setup_env_parser.add_argument(
        "--skip-audio",
        action="store_false",
        dest="generate_audio",
        help="Skip generated chord WAV setup.",
    )
    setup_env_parser.add_argument(
        "--force-audio",
        action="store_true",
        help="Regenerate clean chord WAV files even when WAV files already exist.",
    )
    setup_env_parser.add_argument(
        "--renderer",
        choices=("auto", "pretty-midi", "fluidsynth"),
        default=config.renderer,
        help="Renderer used for generated chord WAV setup.",
    )
    setup_env_parser.add_argument(
        "--max-audio-files",
        type=positive_int,
        help="Limit generated WAV files, useful for setup smoke tests.",
    )

    midi_parser = subparsers.add_parser(
        "generate-midi",
        help="Generate annotated chord MIDI files.",
    )
    midi_parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.midi_output_dir,
        help="Directory where generated .mid files are written.",
    )
    add_dataset_variation_args(midi_parser, config)
    add_humanization_args(midi_parser, config)

    wav_parser = subparsers.add_parser(
        "generate-wav",
        help="Generate annotated chord WAV files.",
    )
    wav_parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.clean_output_dir,
        help="Directory where generated .wav files are written by key.",
    )
    add_dataset_variation_args(wav_parser, config)
    wav_parser.add_argument(
        "--sample-rate",
        type=positive_int,
        default=config.chord_sample_rate,
        help="Output WAV sample rate.",
    )
    wav_parser.add_argument(
        "--renderer",
        choices=("auto", "pretty-midi", "fluidsynth"),
        default=config.renderer,
        help="Audio renderer. Auto uses fluidsynth when available.",
    )
    wav_parser.add_argument(
        "--soundfont",
        type=Path,
        default=config.soundfont_path,
        help="SoundFont path used by the fluidsynth renderer.",
    )
    wav_parser.add_argument(
        "--manifest-path",
        type=Path,
        help="CSV manifest path. Defaults to manifest.csv inside the output directory.",
    )
    wav_parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Skip writing the generated WAV annotation manifest.",
    )
    add_humanization_args(wav_parser, config)


def _add_downloads(subparsers: argparse._SubParsersAction, config: MusicaConfig) -> None:
    noise_download_parser = subparsers.add_parser(
        "download-noises",
        help="Download noise WAV files for augmentation.",
    )
    noise_download_parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.noise_download_dir,
        help="Directory where downloaded noise WAV files are written.",
    )
    noise_download_parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="Noise WAV URL to download. Repeat for multiple files.",
    )
    noise_download_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload files that already exist.",
    )
    noise_download_parser.add_argument(
        "--manifest-path",
        type=Path,
        help="CSV manifest path. Defaults to manifest.csv inside the output directory.",
    )

    soundfont_download_parser = subparsers.add_parser(
        "download-soundfont",
        help="Download the FluidR3 GM SoundFont used by the fluidsynth renderer.",
    )
    soundfont_download_parser.add_argument(
        "--output-path",
        type=Path,
        default=config.soundfont_path,
        help="Path where the .sf2 SoundFont is written.",
    )
    soundfont_download_parser.add_argument(
        "--url",
        default=DEFAULT_SOUNDFONT_URL,
        help="SoundFont URL to download.",
    )
    soundfont_download_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload the SoundFont if the output file already exists.",
    )

    assets_download_parser = subparsers.add_parser(
        "download-assets",
        help="Download external assets: the FluidR3 GM SoundFont and noise WAV files.",
    )
    assets_download_parser.add_argument(
        "--soundfont-output-path",
        type=Path,
        default=config.soundfont_path,
        help="Path where the .sf2 SoundFont is written.",
    )
    assets_download_parser.add_argument(
        "--soundfont-url",
        default=DEFAULT_SOUNDFONT_URL,
        help="SoundFont URL to download.",
    )
    assets_download_parser.add_argument(
        "--noise-output-dir",
        type=Path,
        default=config.noise_download_dir,
        help="Directory where downloaded noise WAV files are written.",
    )
    assets_download_parser.add_argument(
        "--noise-url",
        action="append",
        default=[],
        help="Noise WAV URL to download. Repeat for multiple files.",
    )
    assets_download_parser.add_argument(
        "--noise-manifest-path",
        type=Path,
        help="CSV manifest path for downloaded noises. Defaults to manifest.csv inside the noise output directory.",
    )
    assets_download_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload assets that already exist.",
    )
    assets_download_parser.add_argument(
        "--skip-soundfont",
        action="store_true",
        help="Do not download the SoundFont.",
    )
    assets_download_parser.add_argument(
        "--skip-noises",
        action="store_true",
        help="Do not download noise WAV files.",
    )


def _add_augmentations_and_manifest(
    subparsers: argparse._SubParsersAction, config: MusicaConfig
) -> None:
    noise_augment_parser = subparsers.add_parser(
        "augment-noise",
        help="Mix generated chord WAV files with noise.",
    )
    noise_augment_parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.clean_output_dir,
        help="Directory containing clean chord WAV files.",
    )
    noise_augment_parser.add_argument(
        "--noise-dir",
        type=Path,
        default=config.noise_download_dir,
        help="Directory containing noise WAV files.",
    )
    noise_augment_parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.noisy_output_dir,
        help="Directory where noisy chord WAV files are written.",
    )
    noise_augment_parser.add_argument(
        "--snrs-db",
        type=parse_snrs,
        default=config.noise_snrs_db,
        help="Comma-separated signal-to-noise ratios in dB.",
    )
    noise_augment_parser.add_argument(
        "--mode",
        choices=("cycle", "all"),
        default=config.noise_mode,
        help="Use one cycled noise per chord, or all noise files per chord.",
    )
    noise_augment_parser.add_argument(
        "--max-files",
        type=positive_int,
        help="Limit the number of clean chord files processed.",
    )
    noise_augment_parser.add_argument(
        "--seed",
        type=non_negative_int,
        default=config.seed,
        help="Seed used for deterministic noise segment offsets.",
    )
    noise_augment_parser.add_argument(
        "--manifest-path",
        type=Path,
        help="CSV manifest path. Defaults to manifest.csv inside the output directory.",
    )

    realism_augment_parser = subparsers.add_parser(
        "augment-realistic",
        help="Generate realistic variants of chord WAV files.",
    )
    realism_augment_parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.clean_output_dir,
        help="Directory containing clean chord WAV files.",
    )
    realism_augment_parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.realistic_output_dir,
        help="Directory where realistic chord WAV files are written.",
    )
    realism_augment_parser.add_argument(
        "--variants",
        type=positive_int,
        default=config.realism_variants,
        help="Number of deterministic realistic variants generated per input WAV.",
    )
    realism_augment_parser.add_argument(
        "--sample-rates",
        type=parse_sample_rates,
        default=config.realism_sample_rates,
        help="Comma-separated output sample rates.",
    )
    realism_augment_parser.add_argument(
        "--max-files",
        type=positive_int,
        help="Limit the number of clean chord files processed.",
    )
    realism_augment_parser.add_argument(
        "--seed",
        type=non_negative_int,
        default=config.seed,
        help="Seed used for deterministic realism parameters.",
    )
    realism_augment_parser.add_argument(
        "--keep-duration",
        action="store_true",
        default=config.realism_keep_duration,
        help="Crop or pad augmented audio back to the original input duration.",
    )
    realism_augment_parser.add_argument(
        "--manifest-path",
        type=Path,
        help="CSV manifest path. Defaults to manifest.csv inside the output directory.",
    )

    transpose_augment_parser = subparsers.add_parser(
        "augment-transpose",
        help="Pitch-shift chord WAV files and relabel their roots.",
    )
    transpose_augment_parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.clean_output_dir,
        help="Directory containing chord WAV files named like C_maj.wav.",
    )
    transpose_augment_parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.transposed_output_dir,
        help="Directory where transposed chord WAV files are written.",
    )
    transpose_augment_parser.add_argument(
        "--semitones",
        type=parse_int_list,
        default=config.transpose_semitones,
        help="Comma-separated non-zero semitone shifts, for example -5,7.",
    )
    transpose_augment_parser.add_argument(
        "--roots",
        type=parse_str_list,
        default=config.transpose_roots,
        help="Optional comma-separated roots to augment, for example C,F#,A#.",
    )
    transpose_augment_parser.add_argument(
        "--qualities",
        type=parse_str_list,
        default=config.transpose_qualities,
        help="Optional comma-separated qualities to augment: maj,min,dim.",
    )
    transpose_augment_parser.add_argument(
        "--max-files",
        type=positive_int,
        help="Limit the number of source chord files processed.",
    )
    transpose_augment_parser.add_argument(
        "--manifest-path",
        type=Path,
        help="CSV manifest path. Defaults to manifest.csv inside the output directory.",
    )

    manifest_parser = subparsers.add_parser(
        "build-manifest",
        help="Compile generated, derived, and recorded chord WAV manifests.",
    )
    manifest_parser.add_argument(
        "--output-path",
        type=Path,
        default=config.audio_manifest_path,
        help="Output unified audio manifest path.",
    )
    manifest_parser.add_argument(
        "--train-ratio",
        type=float,
        default=config.manifest_train_ratio,
        help="Fraction of rows assigned to the training split.",
    )
    manifest_parser.add_argument(
        "--val-ratio",
        type=float,
        default=config.manifest_val_ratio,
        help="Fraction of rows assigned to the validation split.",
    )
    manifest_parser.add_argument(
        "--test-ratio",
        type=float,
        default=config.manifest_test_ratio,
        help="Fraction of rows assigned to the test split.",
    )
    manifest_parser.add_argument(
        "--include-missing-audio",
        action="store_true",
        default=config.include_missing_audio,
        help="Keep manifest rows even when the referenced audio file is missing.",
    )


def _add_drift(subparsers: argparse._SubParsersAction) -> None:
    drift_parser = subparsers.add_parser(
        "drift",
        help="Simulate a controlled drift and detect data/concept/performance drift.",
    )
    drift_parser.add_argument(
        "--scenario",
        choices=sorted(DRIFT_SCENARIOS),
        default="combined",
        help="Predefined drift scenario (default: combined).",
    )
    drift_parser.add_argument(
        "--noise-snr-db",
        type=float,
        default=None,
        help="Override: add white noise at this SNR (dB).",
    )
    drift_parser.add_argument(
        "--gain-db", type=float, default=None, help="Override: gain change in dB."
    )
    drift_parser.add_argument(
        "--pitch-semitones",
        type=int,
        default=None,
        help="Override: pitch shift (labels kept -> concept drift).",
    )
    drift_parser.add_argument(
        "--lowpass-hz", type=float, default=None, help="Override: low-pass cutoff frequency."
    )
    drift_parser.add_argument(
        "--samples",
        type=non_negative_int,
        default=200,
        help="Clips per set, 0 = all (default: 200).",
    )
    drift_parser.add_argument(
        "--p-value",
        type=positive_float,
        default=0.05,
        help="Per-feature KS p-value threshold (default: 0.05).",
    )
    drift_parser.add_argument(
        "--share-threshold",
        type=positive_float,
        default=0.3,
        help="Alert when this share of features drifted (default: 0.3).",
    )
    drift_parser.add_argument(
        "--max-accuracy-drop",
        type=positive_float,
        default=0.1,
        help="Tolerated accuracy drop before performance drift (default: 0.1).",
    )
    model_options = drift_parser.add_mutually_exclusive_group()
    model_options.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Keras model (.keras) to evaluate on drifted labelled data.",
    )
    model_options.add_argument(
        "--registry-model", action="store_true", help="Evaluate the configured MLflow champion."
    )
    drift_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/drift"),
        help="Report directory (default: reports/drift).",
    )
    drift_parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 when a drift alert is raised.",
    )
