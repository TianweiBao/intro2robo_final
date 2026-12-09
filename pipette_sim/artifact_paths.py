"""Resolve recorded repository artifacts after moving a checkout; preserve metadata."""
from pathlib import Path, PureWindowsPath

ROOT=Path(__file__).resolve().parent.parent


def repo_artifact_path(value):
    path=Path(value)
    parts=PureWindowsPath(str(value)).parts if '\\' in str(value) else path.parts
    for index,part in enumerate(parts):
        if part in {'outputs','config','data','aruco'}:
            candidate=ROOT.joinpath(*parts[index:])
            if candidate.exists() or not path.exists():
                return candidate
    return path if path.is_absolute() else ROOT/path
