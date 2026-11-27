"""The instruments may leave; the exit codes remain predictable."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from unhertz import __version__
from unhertz.exceptions import UnhertzError
from unhertz.models import (
    ALIASES,
    get_model,
    list_models,
    requires_drumsep,
    resolve_targets,
    select_model,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="unhertz",
        description="Music has layers. Some of them are mistakes.",
        epilog="Also: unhertz models [download MODEL --acknowledge-unclear-license]; "
        "unhertz cache info; unhertz cache clear --stems|--models",
    )
    result.add_argument("input", nargs="?", type=Path, help="Local WAV, FLAC, or MP3 recording")
    operation = result.add_mutually_exclusive_group()
    operation.add_argument("--remove", metavar="INSTRUMENTS")
    operation.add_argument("--isolate", metavar="INSTRUMENTS")
    operation.add_argument("--reduce", metavar="INSTRUMENT:PERCENT,...")
    result.add_argument("--output", "-o", type=Path)
    result.add_argument("--format", choices=("wav", "flac", "mp3"))
    result.add_argument("--force", action="store_true")
    result.add_argument("--model", default="auto", choices=("auto", "htdemucs", "htdemucs_6s"))
    result.add_argument("--drum-model", default="drumsep-6stem", choices=("drumsep-6stem",))
    result.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    result.add_argument("--checkpoint", type=Path, help="Local full-song safetensors checkpoint")
    result.add_argument("--drum-checkpoint", type=Path)
    result.add_argument("--drum-config", type=Path)
    result.add_argument("--cache-dir", type=Path)
    result.add_argument("--no-cache", action="store_true", help="Bypass the separated-stem cache")
    result.add_argument("--list-instruments", action="store_true")
    logging = result.add_mutually_exclusive_group()
    logging.add_argument("--quiet", action="store_true")
    logging.add_argument("--verbose", action="store_true")
    result.add_argument("--version", action="version", version=f"unhertz {__version__}")
    return result


def parse_operation(args: argparse.Namespace) -> tuple[tuple[str, ...], dict | None]:
    if args.isolate is not None:
        return resolve_targets(args.isolate), None
    if args.remove is not None:
        targets = resolve_targets(args.remove)
        return targets, dict.fromkeys(targets, 100.0)
    if args.reduce is None:
        raise UnhertzError("Choose --remove, --isolate, or --reduce.")
    reductions = {}
    all_names = []
    for item in args.reduce.split(","):
        try:
            name, value = item.rsplit(":", 1)
            percent = float(value)
        except ValueError:
            raise UnhertzError("Use --reduce instrument:percent, for example cymbals:75.") from None
        if not math.isfinite(percent) or not 0 <= percent <= 100:
            raise UnhertzError("Reduction must be a finite percentage from 0 to 100.")
        all_names.append(name)
        for stem in resolve_targets(name):
            reductions[stem] = percent
    targets = resolve_targets(all_names)
    return targets, reductions


def output_path(args: argparse.Namespace, targets: tuple[str, ...]) -> tuple[Path, str]:
    extension = args.output.suffix.lower().lstrip(".") if args.output else None
    output_format = args.format or extension or args.input.suffix.lower().lstrip(".")
    if output_format not in {"wav", "flac", "mp3"}:
        raise UnhertzError("Output must be WAV, FLAC, or MP3; specify --format.")
    if extension and extension != output_format:
        raise UnhertzError("--format conflicts with the output filename extension.")
    if args.output:
        destination = args.output
    else:
        suffix = "_".join(sorted(targets)) if args.isolate is not None else "unhertz"
        destination = args.input.with_name(f"{args.input.stem}_{suffix}.{output_format}")
    if destination.resolve() == args.input.resolve():
        raise UnhertzError("The output cannot replace the input recording, even with --force.")
    if destination.exists() and args.input.samefile(destination):
        raise UnhertzError("The output refers to the input recording.")
    if destination.exists() and not args.force:
        raise UnhertzError(f"Output already exists: {destination}. Use --force to replace it.")
    if destination.is_symlink():
        raise UnhertzError("Refusing a symlink output path.")
    if not destination.parent.is_dir():
        raise UnhertzError(f"Output directory does not exist: {destination.parent}")
    return destination, output_format


def _models(argv: list[str]) -> int:
    command = argparse.ArgumentParser(prog="unhertz models")
    command.add_argument("action", nargs="?", choices=("download",))
    command.add_argument("name", nargs="?", choices=tuple(spec.name for spec in list_models()))
    command.add_argument("--acknowledge-unclear-license", action="store_true")
    command.add_argument("--cache-dir", type=Path)
    args = command.parse_args(argv)
    if not args.action:
        for spec in list_models():
            print(f"{spec.name}: {', '.join(spec.stems)}")
            print(f"  Code: {spec.code_license}; weights: {spec.checkpoint_license}")
        print("DrumSep requires the optional pinned mdxnet-infer installation; see docs/MODELS.md.")
        print("Capabilities describe model outputs, not guaranteed isolation quality.")
        return 0
    if not args.name:
        command.error("download requires a model name")
    if not args.acknowledge_unclear_license:
        raise UnhertzError(
            "Checkpoint permissions are unclear and are separate from the MIT code "
            "licence. Review docs/LICENSING.md, then explicitly pass "
            "--acknowledge-unclear-license to download. This grants no usage rights."
        )
    from unhertz.cache import Cache

    cache = Cache(args.cache_dir)
    spec = get_model(args.name)
    print(f"Downloading {spec.name}; weights licence: {spec.checkpoint_license}", file=sys.stderr)
    path = cache.checkpoint(spec.checkpoint_url, spec.checkpoint_sha256, download=True)
    if spec.config_url and spec.config_sha256:
        cache.checkpoint(spec.config_url, spec.config_sha256, download=True)
    print(path)
    return 0


def _cache(argv: list[str]) -> int:
    command = argparse.ArgumentParser(prog="unhertz cache")
    command.add_argument("action", choices=("info", "clear"))
    command.add_argument("--cache-dir", type=Path)
    command.add_argument("--stems", action="store_true")
    command.add_argument("--models", action="store_true")
    args = command.parse_args(argv)
    from unhertz.cache import Cache

    cache = Cache(args.cache_dir)
    if args.action == "info":
        if args.stems or args.models:
            command.error("--stems/--models apply only to clear")
        print(json.dumps(cache.info(), indent=2))
    else:
        if not args.stems and not args.models:
            command.error("choose --stems and/or --models to clear")
        removed, busy = cache.clear(models=args.models, stems=args.stems)
        print(f"Removed {removed} entries; skipped {busy} active entries.")
    return 0


def _process(args: argparse.Namespace) -> int:
    if args.list_instruments:
        if any(value is not None for value in (args.remove, args.reduce, args.isolate)):
            raise UnhertzError("Use --list-instruments separately from an audio operation.")
        for spec in list_models():
            print(f"{spec.name}: {', '.join(spec.stems)}")
        print("Aliases: " + "; ".join(f"{key}={','.join(value)}" for key, value in ALIASES.items()))
        return 0
    if args.input is None or not args.input.is_file():
        raise UnhertzError("Provide an existing local WAV, FLAC, or MP3 input file.")
    targets, reductions = parse_operation(args)
    select_model(targets, args.model)
    if not requires_drumsep(targets) and (args.drum_checkpoint or args.drum_config):
        raise UnhertzError("Drum checkpoint/configuration options require a drum sub-stem target.")
    destination, output_format = output_path(args, targets)
    from unhertz.audio import read_audio, write_audio
    from unhertz.cache import Cache, file_hash
    from unhertz.remix import remix
    from unhertz.separation import separate_targets

    def report(message: str) -> None:
        if not args.quiet:
            print(message, file=sys.stderr, flush=True)

    started = time.monotonic()
    report(f"Decoding {args.input.name}...")
    content_hash = file_hash(args.input)
    original = read_audio(args.input)
    if file_hash(args.input) != content_hash:
        raise UnhertzError("Input changed during decoding. Retry with a stable input file.")
    active = tuple(name for name in targets if reductions is None or reductions[name] != 0)
    if active:
        stems = separate_targets(
            original,
            active,
            cache=Cache(args.cache_dir),
            input_hash=content_hash,
            model=args.model,
            device=args.device,
            checkpoint=args.checkpoint,
            drum_checkpoint=args.drum_checkpoint,
            drum_config=args.drum_config,
            use_cache=not args.no_cache,
            report=report,
        )
        result = remix(
            original,
            stems,
            reductions={name: reductions[name] for name in active} if reductions else None,
            isolate=targets if reductions is None else None,
        )
    else:
        result = original
    gain = write_audio(result, destination, output_format, force=args.force)
    if gain < 1:
        report(
            f"Applied uniform output gain {gain:.6f} ({20 * math.log10(gain):.2f} dB) "
            "to preserve headroom."
        )
    report(
        f"Saved in {time.monotonic() - started:.1f}s. Your mixing decisions remain under review."
    )
    print(destination)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and argv[0] == "models":
            return _models(argv[1:])
        if argv and argv[0] == "cache":
            return _cache(argv[1:])
        for option in ("--remove", "--isolate", "--reduce"):
            if sum(item.split("=", 1)[0] == option for item in argv) > 1:
                raise UnhertzError(f"Specify {option} once, with a comma-separated list.")
        return _process(parser().parse_args(argv))
    except KeyboardInterrupt:
        print("unhertz: interrupted; no incomplete output was published.", file=sys.stderr)
        return 130
    except MemoryError:
        print(
            "unhertz: insufficient host RAM. Try a shorter recording or close other "
            "applications; CPU mode still needs RAM for full-track stems.",
            file=sys.stderr,
        )
        return 1
    except (UnhertzError, OSError) as exc:
        print(f"unhertz: {exc}", file=sys.stderr)
        if "--verbose" in argv:
            import traceback

            traceback.print_exc(file=sys.stderr)
        return 1
    except Exception as exc:
        print(
            f"unhertz: processing failed ({type(exc).__name__}): {exc}. "
            "Use --verbose for diagnostic details.",
            file=sys.stderr,
        )
        if "--verbose" in argv:
            import traceback

            traceback.print_exc(file=sys.stderr)
        return 1
