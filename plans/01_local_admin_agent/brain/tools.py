"""Small file tools confined to a caller supplied sandbox root."""
from pathlib import Path

MAX_READ_BYTES = 1024 * 1024


def _inside(root: str | Path, path: str) -> Path:
    base = Path(root).resolve()
    candidate = (base / path).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError("path escapes sandbox root")
    return candidate


def ls(root: str | Path, path: str = ".") -> list[str]:
    target = _inside(root, path)
    if not target.is_dir():
        raise NotADirectoryError(path)
    return sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())


def read_file(root: str | Path, path: str) -> str:
    target = _inside(root, path)
    with target.open("rb") as stream:
        data = stream.read(MAX_READ_BYTES + 1)
    if len(data) > MAX_READ_BYTES:
        raise ValueError("file exceeds read size limit")
    if b"\0" in data:
        raise ValueError("binary files are not supported")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("file is not valid UTF-8 text") from exc


def edit_file(root: str | Path, path: str, old: str, new: str) -> bool:
    target = _inside(root, path)
    content = target.read_text(encoding="utf-8")
    if not old or content.count(old) != 1:
        return False
    target.write_text(content.replace(old, new), encoding="utf-8")
    return True
