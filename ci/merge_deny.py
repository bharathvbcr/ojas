#!/usr/bin/env python3
"""Merge canonical deny-baseline.toml with an optional repo-specific overlay TOML.

Usage:
    python3 ci/merge_deny.py --baseline ci/deny-baseline.toml [--overlay deny-overlay.toml] --output /tmp/deny.toml
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tomllib
from typing import Any


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in overlay.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        elif key in merged and isinstance(merged[key], list) and isinstance(val, list):
            combined = list(merged[key])
            for item in val:
                if item not in combined:
                    combined.append(item)
            merged[key] = combined
        else:
            merged[key] = val
    return merged


def format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        inner = ", ".join(format_scalar(v) for v in value)
        return f"[{inner}]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def format_table(data: dict[str, Any], prefix: list[str] | None = None) -> str:
    prefix = prefix or []
    lines: list[str] = []
    scalars: list[tuple[str, Any]] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    array_tables: list[tuple[str, list[dict[str, Any]]]] = []

    for key, val in data.items():
        if isinstance(val, dict):
            tables.append((key, val))
        elif isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
            array_tables.append((key, val))
        else:
            scalars.append((key, val))

    if prefix and scalars:
        lines.append(f"[{'.'.join(prefix)}]")
    for key, val in scalars:
        lines.append(f"{key} = {format_scalar(val)}")
    if lines:
        lines.append("")

    for key, items in array_tables:
        header = ".".join(prefix + [key])
        for item in items:
            lines.append(f"[[{header}]]")
            for k, v in item.items():
                lines.append(f"{k} = {format_scalar(v)}")
            lines.append("")

    for key, subtable in tables:
        rendered = format_table(subtable, prefix + [key])
        if rendered:
            lines.append(rendered.rstrip("\n"))
            lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge cargo-deny baseline and overlay TOML files.")
    parser.add_argument("--baseline", required=True, type=pathlib.Path)
    parser.add_argument("--overlay", type=pathlib.Path, default=None)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)

    with args.baseline.open("rb") as f:
        merged = tomllib.load(f)

    if args.overlay is not None:
        if not args.overlay.is_file():
            print(f"error: overlay file not found: {args.overlay}", file=sys.stderr)
            return 2
        with args.overlay.open("rb") as f:
            overlay = tomllib.load(f)
        merged = deep_merge(merged, overlay)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(format_table(merged), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
