"""Small, testable policy helpers for selecting safe swapfile creation."""
from __future__ import annotations

import argparse


def creation_strategy(fstype: str, has_btrfs_mkswapfile: bool,
                     has_chattr: bool) -> str:
    """Choose the safe creation method for a detected filesystem type."""
    if fstype == "btrfs":
        if has_btrfs_mkswapfile:
            return "btrfs-mkswapfile"
        if has_chattr:
            return "btrfs-nocow-fallocate"
        raise ValueError("btrfs swapfile needs btrfs mkswapfile or chattr +C")
    return "fallocate"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fstype")
    parser.add_argument("--btrfs-mkswapfile", action="store_true")
    parser.add_argument("--chattr", action="store_true")
    args = parser.parse_args()
    try:
        print(creation_strategy(args.fstype, args.btrfs_mkswapfile, args.chattr))
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
