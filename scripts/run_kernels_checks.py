import argparse
import logging
import os
import shutil
import subprocess
from pathlib import Path

ORG = "kernels-community"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Run `kernel-builder check-abi` for every top-level directory in the current repository.")
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Local path whose immediate subdirectories will be checked. Defaults to the current directory.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[".github", "scripts"],
        help="Directory name to skip. Can be passed multiple times. Defaults to .github.",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Whether to clear the cache after running `kernel-builder check-abi`.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print commands instead of executing them.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging output.",
    )
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def discover_kernel_dirs(root: Path, excludes: list[str]) -> list[str]:
    filtered = {exclude.strip() for exclude in excludes}
    try:
        entries = sorted(root.iterdir(), key=lambda path: path.name)
    except OSError as err:
        raise RuntimeError(f"Unable to list directories under {root}: {err}") from err

    directories = []
    for entry in entries:
        name = entry.name
        if name in filtered:
            continue
        # Ported kernels keep build.toml in <kernel>/src.
        elif entry.is_dir() and not (
            (entry / "build.toml").exists() or (entry / "src" / "build.toml").exists()
        ):
            logging.debug(f"Skipping {name} because it doesn't contain a `build.toml`.")
            continue
        if entry.is_dir():
            directories.append(name)
    return directories


def _cache_root() -> Path:
    if hub_cache := os.getenv("HF_HUB_CACHE"):
        return Path(hub_cache).expanduser()
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _delete_kernel_cache(org: str, directory: str) -> None:
    cache_root = _cache_root()
    if not cache_root.exists():
        logging.debug("Cache root %s does not exist; nothing to delete.", cache_root)
        return

    pattern = f"kernels--{org}--{directory}*"
    matches = list(cache_root.glob(pattern))
    if not matches:
        logging.debug(f"No cache entries matched {pattern} under {cache_root}.")
        return

    for match in matches:
        try:
            shutil.rmtree(match)
        except OSError as err:
            logging.error(f"❌ Cache cleanup failed for {match}: {err}")
        else:
            logging.debug(f"Deleted cache entry {match}")


def _list_build_variants(repo_id: str) -> list[str]:
    # Imported lazily so that `--dry-run` does not require the `kernels` package.
    from huggingface_hub import RepoFolder
    from kernels._internals.hf_hub import _get_hf_api

    entries = _get_hf_api().list_repo_tree(repo_id, path_in_repo="build", repo_type="kernel")
    return sorted(entry.path.split("/")[-1] for entry in entries if isinstance(entry, RepoFolder))


def _download_kernel_build(repo_id: str, variant: str) -> Path:
    """Download one build variant of a Hub kernel and return the snapshot path.

    `kernel-builder check-abi` operates on a local kernel directory containing a
    `build/` folder with the compiled variants, so we fetch a snapshot from the
    Hub before handing the path to the checker. Variants are fetched one at a
    time since all of them together (e.g. 70 GB for `layer-norm`) do not fit on
    the runner disk.
    """
    from kernels._internals.hf_hub import _get_cache_dir, _get_hf_api

    snapshot = _get_hf_api().snapshot_download(
        repo_id,
        repo_type="kernel",
        allow_patterns=[f"build/{variant}/*"],
        cache_dir=_get_cache_dir(),
    )
    return Path(snapshot)


def _check_variant(directory: str, variant: str) -> str | None:
    """Return `fail` or `error` for a variant that did not pass, else `None`."""
    target = f"{ORG}/{directory}"
    logging.info("⬇️  Downloading %s for %s", variant, target)
    try:
        kernel_dir = _download_kernel_build(target, variant)
    except Exception as err:
        logging.error(f"❌ Failed to download {variant} for {target}: {err}")
        return "error"

    command = ["kernel-builder", "check-abi", str(kernel_dir)]
    logging.info("🧪 Running %s", " ".join(command))
    try:
        completed = subprocess.run(command, check=False)
    except Exception as err:
        logging.error(f"❌ Execution failed for {directory}: {err}")
        return "error"
    return "fail" if completed.returncode != 0 else None


def run_kernels_checks(directories: list[str], dry_run: bool, clear_cache: bool = False) -> dict[str, str]:
    """Return each directory that did not pass, mapped to `fail` when `check-abi`
    rejected a variant or `error` when the check could not run (download or exec error)."""
    failures = {}
    for directory in directories:
        target = f"{ORG}/{directory}"
        if dry_run:
            logging.info("🧪 Would run `kernel-builder check-abi` for %s", target)
            continue

        try:
            variants = _list_build_variants(target)
        except Exception as err:
            logging.error(f"❌ Failed to list build variants for {target}: {err}")
            failures[directory] = "error"
            continue

        results = set()
        for variant in variants:
            results.add(_check_variant(directory, variant))
            if clear_cache:
                _delete_kernel_cache(ORG, directory)

        if "fail" in results:
            failures[directory] = "fail"
        elif "error" in results:
            failures[directory] = "error"

    return failures


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        format="%(levelname)s: %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    root_path = Path(args.root).resolve()
    logging.debug(f"Using root path {root_path}")

    try:
        directories = discover_kernel_dirs(root_path, args.exclude)
    except RuntimeError as err:
        logging.error(err)
        return 1

    if not directories:
        logging.error(f"⛔️ No kernel directories found in {root_path}.")
        return 1

    logging.info(f"🧪 Checking {len(directories)} kernel directories: {directories=}.")

    failures = run_kernels_checks(directories, args.dry_run, args.clear_cache)
    if failures:
        logging.error(
            "❌ ABI check failed for %d directories: %s",
            len(failures),
            ", ".join(sorted(failures)),
        )
        return 1

    logging.info("✅ All kernels checks completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
