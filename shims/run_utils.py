"""Utilities for keeping workflow output runs isolated and traceable."""

from datetime import datetime
from pathlib import Path
from os import PathLike
import re


_RUN_DIRECTORY_PATTERN = re.compile(
    r"^run_(\d{8}_\d{6}(?:_\d{6})?)(?:_(\d+))?$"
)


def create_run_dir(category: str, root: str | PathLike[str] = "outputs") -> Path:
    """Create and return a unique timestamped directory for one workflow run.

    ``mkdir(exist_ok=False)`` makes the allocation atomic when two executions
    start during the same microsecond. Existing category files and directories
    are never touched.
    """
    category_dir = Path(root) / category
    category_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    for suffix in range(1000):
        name = f"run_{timestamp}" if suffix == 0 else f"run_{timestamp}_{suffix}"
        run_dir = category_dir / name
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        return run_dir

    raise RuntimeError(f"Unable to allocate a unique run directory under {category_dir}")


def latest_run_dir(category: str, root: str | PathLike[str] = "outputs") -> Path | None:
    """Return the newest run directory for a category, if one exists."""
    runs = list_run_dirs(category, root)
    return runs[0] if runs else None


def list_run_dirs(category: str, root: str | PathLike[str] = "outputs") -> list[Path]:
    """Return valid run directories newest first.

    Only directories created by :func:`create_run_dir` are included.  Sorting
    through the parsed timestamp also handles microsecond and collision suffix
    values consistently instead of relying on filesystem iteration order.
    """
    category_dir = Path(root) / category
    if not category_dir.is_dir():
        return []

    runs = [
        path for path in category_dir.iterdir()
        if path.is_dir() and _RUN_DIRECTORY_PATTERN.match(path.name)
    ]
    return sorted(runs, key=_run_directory_sort_key, reverse=True)


def _run_directory_sort_key(path: Path) -> tuple[datetime, int, str]:
    """Sort run folders by timestamp and then the numeric collision suffix."""
    match = _RUN_DIRECTORY_PATTERN.match(path.name)
    if not match:
        return datetime.min, -1, path.name

    timestamp, suffix = match.groups()
    timestamp_format = (
        "%Y%m%d_%H%M%S_%f" if timestamp.count("_") == 2
        else "%Y%m%d_%H%M%S"
    )
    return datetime.strptime(timestamp, timestamp_format), int(suffix or 0), path.name


def resolve_run_dir(category: str, run_dir: str | PathLike[str] | None = None) -> Path:
    """Use a supplied run directory or atomically allocate an isolated one."""
    if run_dir is None:
        return create_run_dir(category)

    resolved = Path(run_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def list_result_paths(
    category: str,
    filename: str,
    root: str | PathLike[str] = "outputs",
) -> list[Path]:
    """List existing result files for a category, newest run first."""
    return [
        run_dir / filename
        for run_dir in list_run_dirs(category, root)
        if (run_dir / filename).is_file()
    ]


def resolve_result_path(
    category: str,
    filename: str,
    run_path: str | PathLike[str] | None = None,
    root: str | PathLike[str] = "outputs",
) -> Path:
    """Resolve an explicit result run or default to the newest available run.

    ``run_path`` may be either a run directory or the result CSV itself.  An
    explicit path is never replaced by a newer run, which makes comparisons
    between historical reports safe.  If no run has been created yet, the
    legacy category-level path is returned for backward compatibility.
    """
    if run_path is not None:
        candidate = Path(run_path)

        # A non-existent path ending in .csv is still an explicit file choice;
        # callers should receive that path so the eventual read reports the
        # useful missing-file error.
        if candidate.suffix.lower() == ".csv" or candidate.is_file():
            return candidate

        # Accept a generated run name as a convenience in addition to a full
        # path, while leaving arbitrary explicit directories untouched.
        if not candidate.exists() and len(candidate.parts) == 1:
            candidate = Path(root) / category / candidate
        return candidate / filename

    latest = latest_run_dir(category, root)
    if latest is not None:
        latest_result = latest / filename
        if latest_result.is_file():
            return latest_result

    return Path(root) / category / filename


def resolve_results_path(
    category: str,
    filename: str,
    run_path: str | PathLike[str] | None = None,
    root: str | PathLike[str] = "outputs",
) -> Path:
    """Plural alias for :func:`resolve_result_path` used by report consumers."""
    return resolve_result_path(category, filename, run_path=run_path, root=root)