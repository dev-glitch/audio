#!/usr/bin/env python3
"""Compatibility wrapper for the Rust `merge_custom_heads` CLI."""

from __future__ import annotations

from rust_cli_wrapper import exec_rust_cli


def main() -> None:
    exec_rust_cli("merge_custom_heads")


if __name__ == "__main__":
    main()
