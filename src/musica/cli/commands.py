"""Implementations of Musica audio and drift commands."""

from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path
from urllib.error import HTTPError, URLError

from musica.audio.chords import (
    HumanizationConfig,
    generate_chord_midi_files,
    generate_chord_wav_files,
    write_generated_audio_manifest,
)
from musica.audio.io import list_wav_files
from musica.audio.manifest import build_audio_manifest
from musica.augmentation.noise import (
    DEFAULT_INTERNET_NOISES,
    augment_wav_dataset_with_noise,
    download_noise_wavs,
    download_url,
    noise_sources_from_urls,
)
from musica.augmentation.realism import augment_wav_dataset_with_realism
from musica.augmentation.transpose import augment_wav_dataset_with_transposition
from musica.config import MusicaConfig
from musica.drift.simulation import SCENARIOS as DRIFT_SCENARIOS
from musica.workflows.audio_bootstrap import ensure_training_audio_dataset

DEFAULT_SOUNDFONT_URL = "https://musical-artifacts.com/artifacts/738/FluidR3_GM.sf2"
SETUP_ENV_COMMANDS = {
    "macos": ("brew install fluid-synth",),
    "linux": (
        "sudo apt install fluidsynth",
        "sudo dnf install fluidsynth",
        "sudo pacman -S fluidsynth",
    ),
    "windows": ("choco install fluidsynth",),
}


def humanization_config(args: argparse.Namespace) -> HumanizationConfig:
    return HumanizationConfig(
        enabled=args.humanize,
        onset_spread_seconds=max(0.0, args.humanize_onset_ms) / 1000.0,
        velocity_jitter=max(0, args.velocity_jitter),
    )


def run_drift_command(args: argparse.Namespace, config: MusicaConfig) -> None:
    from dataclasses import replace

    from musica.drift.pipeline import run_drift

    scenario = DRIFT_SCENARIOS[args.scenario]
    overrides = {
        "noise_snr_db": args.noise_snr_db,
        "gain_db": args.gain_db,
        "pitch_semitones": args.pitch_semitones,
        "lowpass_hz": args.lowpass_hz,
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if overrides:
        scenario = replace(scenario, name=f"{scenario.name}-custom", **overrides)

    result = run_drift(
        config,
        scenario,
        output_dir=args.output_dir,
        model_path=args.model,
        registry_model=args.registry_model,
        n_samples=args.samples,
        p_value_threshold=args.p_value,
        share_threshold=args.share_threshold,
        max_accuracy_drop=args.max_accuracy_drop,
    )
    summary = result.detection.summary()
    print(f"Scenario: {scenario.name}")
    print(f"Drift types: {', '.join(result.drift_types)}")
    print(f"Drift share: {summary['drift_share']} (threshold {summary['share_threshold']})")
    print(f"Drifted features: {', '.join(summary['drifted_columns']) or '-'}")
    if result.performance:
        perf = result.performance
        print(
            f"Accuracy: reference={perf.reference_accuracy:.3f} "
            f"recent={perf.current_accuracy:.3f} drop={perf.accuracy_drop:.3f}"
        )
    print(f"Reports: {result.json_path} | {result.html_path}")
    if args.fail_on_drift and result.drift_types != ["no_drift"]:
        raise SystemExit(2)


def run_generate_midi(args: argparse.Namespace, config: MusicaConfig) -> None:
    generated = generate_chord_midi_files(
        args.output_dir,
        duration=args.duration,
        durations=args.durations,
        repetitions=args.repetitions,
        max_files=args.max_files,
        octave_offsets=config.octave_offsets,
        velocities=config.velocities,
        instrument_programs=config.instrument_programs,
        humanization=humanization_config(args),
        random_seed=args.seed,
    )
    print(f"Generated {len(generated)} MIDI files in {args.output_dir}")


def run_generate_wav(args: argparse.Namespace, config: MusicaConfig) -> None:
    generated = generate_chord_wav_files(
        args.output_dir,
        duration=args.duration,
        durations=args.durations,
        repetitions=args.repetitions,
        max_files=args.max_files,
        sample_rate=args.sample_rate,
        octave_offsets=config.octave_offsets,
        velocities=config.velocities,
        instrument_programs=config.instrument_programs,
        renderer=args.renderer,
        soundfont_path=args.soundfont,
        humanization=humanization_config(args),
        random_seed=args.seed,
    )
    renderer = generated[0].renderer if generated else args.renderer
    print(f"Generated {len(generated)} WAV files in {args.output_dir} using {renderer}")
    if not args.no_manifest:
        manifest_path = args.manifest_path or args.output_dir / "manifest.csv"
        write_generated_audio_manifest(generated, manifest_path)
        print(f"Wrote manifest to {manifest_path}")


def run_download_noises(args: argparse.Namespace, config: MusicaConfig) -> None:
    sources = noise_sources_from_urls(args.url) if args.url else DEFAULT_INTERNET_NOISES
    downloaded = download_noise_wavs(
        args.output_dir,
        sources=sources,
        overwrite=args.overwrite,
        manifest_path=args.manifest_path,
    )
    print(f"Downloaded {len(downloaded)} noise WAV files in {args.output_dir}")


def run_download_soundfont(args: argparse.Namespace, config: MusicaConfig) -> None:
    downloaded = download_soundfont(
        args.output_path,
        url=args.url,
        overwrite=args.overwrite,
    )
    if downloaded:
        print(f"Downloaded SoundFont to {args.output_path}")
    else:
        print(f"SoundFont already exists at {args.output_path}")


def download_soundfont(output_path: Path, *, url: str, overwrite: bool = False) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        return False

    download_url(url, output_path)
    return True


def run_download_assets(args: argparse.Namespace, config: MusicaConfig) -> None:
    if args.skip_soundfont and args.skip_noises:
        raise ValueError("At least one asset type must be enabled")

    if not args.skip_soundfont:
        downloaded_soundfont = download_soundfont(
            args.soundfont_output_path,
            url=args.soundfont_url,
            overwrite=args.overwrite,
        )
        if downloaded_soundfont:
            print(f"Downloaded SoundFont to {args.soundfont_output_path}")
        else:
            print(f"SoundFont already exists at {args.soundfont_output_path}")

    if not args.skip_noises:
        sources = (
            noise_sources_from_urls(args.noise_url) if args.noise_url else DEFAULT_INTERNET_NOISES
        )
        downloaded_noises = download_noise_wavs(
            args.noise_output_dir,
            sources=sources,
            overwrite=args.overwrite,
            manifest_path=args.noise_manifest_path,
        )
        print(f"Downloaded {len(downloaded_noises)} noise WAV files in {args.noise_output_dir}")


def run_augment_noise(args: argparse.Namespace, config: MusicaConfig) -> None:
    generated = augment_wav_dataset_with_noise(
        args.input_dir,
        args.noise_dir,
        args.output_dir,
        snrs_db=args.snrs_db,
        mode=args.mode,
        max_files=args.max_files,
        random_seed=args.seed,
        manifest_path=args.manifest_path,
    )
    print(f"Generated {len(generated)} noisy WAV files in {args.output_dir}")


def run_augment_realistic(args: argparse.Namespace, config: MusicaConfig) -> None:
    generated = augment_wav_dataset_with_realism(
        args.input_dir,
        args.output_dir,
        variants=args.variants,
        sample_rates=args.sample_rates,
        max_files=args.max_files,
        random_seed=args.seed,
        keep_duration=args.keep_duration,
        manifest_path=args.manifest_path,
    )
    print(f"Generated {len(generated)} realistic WAV files in {args.output_dir}")


def run_augment_transpose(args: argparse.Namespace, config: MusicaConfig) -> None:
    generated = augment_wav_dataset_with_transposition(
        args.input_dir,
        args.output_dir,
        semitones=args.semitones,
        roots=args.roots,
        qualities=args.qualities,
        max_files=args.max_files,
        manifest_path=args.manifest_path,
    )
    print(f"Generated {len(generated)} transposed WAV files in {args.output_dir}")


def run_build_manifest(args: argparse.Namespace, config: MusicaConfig) -> None:
    summary = build_audio_manifest(
        args.output_path,
        config=config,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        include_missing_audio=args.include_missing_audio,
    )
    print(f"Wrote {summary.rows_written} rows to {summary.output_path}")
    if summary.rows_skipped:
        print(f"Skipped {summary.rows_skipped} unavailable or invalid rows")
    print(f"Datasets: {summary.dataset_counts}")
    print(f"Splits: {summary.split_counts}")


def run_setup_env(args: argparse.Namespace, config: MusicaConfig) -> None:
    project_root = Path.cwd()
    target_platform = resolve_setup_platform(args.platform)
    soundfont_path = config.resolve_path(project_root, config.soundfont_path)
    noise_dir = config.resolve_path(project_root, config.noise_download_dir)
    dataset_dir = config.resolve_path(project_root, config.dataset_dir)

    print("Musica reproducible setup")
    print("")
    print("Reference setup commands:")
    print("  uv sync --extra dev")
    for command in SETUP_ENV_COMMANDS[target_platform]:
        print(f"  {command}")
    print("  uv run musica download-assets")
    print("  uv run python main.py --audio-only")
    print("  uv run pytest")
    print("")
    print("Configured paths:")
    print(f"  SoundFont: {soundfont_path}")
    print(f"  Noises:    {noise_dir}")
    print(f"  Dataset:   {dataset_dir}")
    print("")

    print("Setup steps:")
    print("  SKIP python dependencies: command is running inside the project environment")

    fluidsynth_path = shutil.which("fluidsynth")
    if fluidsynth_path:
        print(f"  SKIP FluidSynth: found at {fluidsynth_path}")
    else:
        print("  TODO FluidSynth: not found on PATH")
        print("       install one of: " + " OR ".join(SETUP_ENV_COMMANDS[target_platform]))

    if args.plan_only:
        print("  PLAN assets: would ensure SoundFont and noise WAV files")
        print(
            "  PLAN audio: would ensure clean, noisy, realistic, "
            "and copy assets/recorded into recorded"
        )
        print("")
        print("Plan only: no files were changed.")
        return

    if args.download_assets:
        if soundfont_path.exists() and not args.overwrite_assets:
            print(f"  SKIP SoundFont: already exists at {soundfont_path}")
        else:
            try:
                download_soundfont(
                    soundfont_path,
                    url=DEFAULT_SOUNDFONT_URL,
                    overwrite=args.overwrite_assets,
                )
            except (HTTPError, URLError, OSError) as error:
                if args.renderer == "fluidsynth":
                    raise RuntimeError(
                        "SoundFont download failed and --renderer fluidsynth "
                        f"requires {soundfont_path}: {error}"
                    ) from error
                print(f"  WARN SoundFont: download failed ({error})")
                print("       continuing without SoundFont; auto renderer will use PrettyMIDI")
            else:
                print(f"  DONE SoundFont: ready at {soundfont_path}")

        existing_noise_files = list_wav_files(noise_dir) if noise_dir.exists() else []
        if len(existing_noise_files) >= len(DEFAULT_INTERNET_NOISES) and not args.overwrite_assets:
            print(f"  SKIP noise WAV files: {len(existing_noise_files)} already in {noise_dir}")
        else:
            downloaded_noises = download_noise_wavs(
                noise_dir,
                sources=DEFAULT_INTERNET_NOISES,
                overwrite=args.overwrite_assets,
            )
            print(f"  DONE noise WAV files: {len(downloaded_noises)} ready in {noise_dir}")
    else:
        print("  SKIP assets: disabled by --skip-assets")

    if args.generate_audio:
        result = ensure_training_audio_dataset(
            config,
            project_root,
            renderer=args.renderer,
            max_files=args.max_audio_files,
            force=args.force_audio,
            include_derived=True,
        )
        if result.generated:
            print(
                f"  DONE clean chord WAV files: generated {result.generated_count} in {result.output_dir} "
                f"using {result.renderer}"
            )
            print(f"Wrote manifest to {result.manifest_path}")
        else:
            print(
                f"  SKIP clean chord WAV files: {result.wav_count} already in {result.dataset_dir}"
            )
        if result.noisy_generated_count:
            print(
                f"  DONE noisy chord WAV files: generated {result.noisy_generated_count} "
                f"in {result.noisy_output_dir}"
            )
        else:
            noisy_count = (
                len(list_wav_files(result.noisy_output_dir)) if result.noisy_output_dir else 0
            )
            print(
                f"  SKIP noisy chord WAV files: {noisy_count} already in {result.noisy_output_dir}"
            )
        if result.realistic_generated_count:
            print(
                f"  DONE realistic chord WAV files: generated {result.realistic_generated_count} "
                f"in {result.realistic_output_dir}"
            )
        else:
            realistic_count = (
                len(list_wav_files(result.realistic_output_dir))
                if result.realistic_output_dir
                else 0
            )
            print(
                f"  SKIP realistic chord WAV files: {realistic_count} "
                f"already in {result.realistic_output_dir}"
            )
        if result.recorded_copied_count:
            print(
                f"  DONE recorded audio files: copied {result.recorded_copied_count} "
                f"from {result.recorded_source_dir} to {result.recorded_dir}"
            )
        else:
            recorded_count = len(list_wav_files(result.recorded_dir)) if result.recorded_dir else 0
            print(
                f"  SKIP recorded audio files: {recorded_count} already synced "
                f"from {result.recorded_source_dir} to {result.recorded_dir}"
            )
    else:
        print("  SKIP audio: disabled by --skip-audio")


def resolve_setup_platform(requested_platform: str) -> str:
    if requested_platform != "auto":
        return requested_platform

    system = platform.system().lower()
    if system == "darwin":
        return "macos"
    if system == "windows":
        return "windows"
    return "linux"
