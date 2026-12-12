"""Canonical repository paths shared across clover_offload modules."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"
PATCHES_DIR = REPO_ROOT / "patches"
DATA_DIR = REPO_ROOT / "data"
PROMPTS_PATH = DATA_DIR / "prompts.jsonl"
