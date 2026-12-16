"""Inspect a streaming subset of roneneldan/TinyStories before tokenizer training."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

DATASET_NAME = "roneneldan/TinyStories"
TRAIN_DOCS = 20_000
VAL_DOCS = 1_000
SEED = 42
SHUFFLE_BUFFER_SIZE = 10_000
NUM_SAMPLE_STORIES = 3


@dataclass(frozen=True)
class CorpusStats:
    split: str
    num_docs: int
    total_chars: int
    total_bytes: int
    avg_chars: float
    avg_bytes: float
    min_bytes: int
    max_bytes: int


def demonstrate_char_vs_byte_length() -> None:
    """Contrast Unicode character length with UTF-8 byte length."""
    samples = [
        ("text_1", "Hello world"),
        ("text_2", "నమస్కారం"),
    ]
    print("=" * 72)
    print("Unicode Characters vs. UTF-8 Bytes (Byte-Level BPE Motivation)")
    print("=" * 72)
    for label, text in samples:
        char_len = len(text)
        byte_len = len(text.encode("utf-8"))
        print(
            f"{label}: {text!r}\n"
            f"  len(text)                 = {char_len} Unicode code points\n"
            f"  len(text.encode('utf-8')) = {byte_len} UTF-8 bytes "
            f"({byte_len / char_len:.2f} bytes/char)"
        )
    print()


def inspect_split(
    split: str,
    num_docs: int,
    seed: int = SEED,
    buffer_size: int = SHUFFLE_BUFFER_SIZE,
    sample_count: int = NUM_SAMPLE_STORIES,
) -> tuple[CorpusStats, list[str]]:
    """Stream a reproducible subset of a split and compute corpus statistics."""
    dataset = load_dataset(DATASET_NAME, split=split, streaming=True)
    subset = dataset.shuffle(seed=seed, buffer_size=buffer_size).take(num_docs)

    doc_count = 0
    total_chars = 0
    total_bytes = 0
    min_bytes: int | None = None
    max_bytes = 0
    samples: list[str] = []

    for example in subset:
        text: str = example["text"]
        char_len = len(text)
        byte_len = len(text.encode("utf-8"))

        doc_count += 1
        total_chars += char_len
        total_bytes += byte_len
        min_bytes = byte_len if min_bytes is None else min(min_bytes, byte_len)
        max_bytes = max(max_bytes, byte_len)

        if len(samples) < sample_count:
            samples.append(text)

    if doc_count == 0:
        raise ValueError(f"No documents loaded for split={split!r}.")

    stats = CorpusStats(
        split=split,
        num_docs=doc_count,
        total_chars=total_chars,
        total_bytes=total_bytes,
        avg_chars=total_chars / doc_count,
        avg_bytes=total_bytes / doc_count,
        min_bytes=min_bytes if min_bytes is not None else 0,
        max_bytes=max_bytes,
    )
    return stats, samples


def print_stats(stats: CorpusStats) -> None:
    """Print formatted summary statistics for a corpus subset."""
    bytes_per_char = stats.total_bytes / stats.total_chars if stats.total_chars else 0.0
    print("=" * 72)
    print(f"Subset Statistics: {stats.split}")
    print("=" * 72)
    print(f"Number of documents           : {stats.num_docs:,}")
    print(f"Total Unicode characters      : {stats.total_chars:,}")
    print(f"Total UTF-8 bytes             : {stats.total_bytes:,}")
    print(f"Average chars per document    : {stats.avg_chars:,.2f}")
    print(f"Average bytes per document    : {stats.avg_bytes:,.2f}")
    print(f"Min document length (bytes)   : {stats.min_bytes:,}")
    print(f"Max document length (bytes)   : {stats.max_bytes:,}")
    print(f"UTF-8 bytes / char ratio      : {bytes_per_char:.6f}")
    print()


def inspect_raw_stories(stories: list[str], split: str) -> None:
    """Display raw stories and structural details (whitespace, punctuation, boundaries)."""
    print("=" * 72)
    print(f"Sample Raw Stories ({split}, first {len(stories)})")
    print("=" * 72)
    for idx, story in enumerate(stories, start=1):
        char_len = len(story)
        byte_len = len(story.encode("utf-8"))
        leading_ws = len(story) - len(story.lstrip())
        trailing_ws = len(story) - len(story.rstrip())
        newline_count = story.count("\n")
        cr_count = story.count("\r")
        non_ascii = sorted({ch for ch in story if ord(ch) >= 128})

        print(f"--- Story {idx} ---")
        print(
            f"Length: {char_len:,} chars | {byte_len:,} bytes | "
            f"leading_ws={leading_ws}, trailing_ws={trailing_ws}, "
            f"newlines={newline_count}, cr={cr_count}"
        )
        print(f"Non-ASCII chars: {non_ascii if non_ascii else 'None'}")
        print("Raw repr:")
        print(repr(story))
        print("Rendered text:")
        print(story)
        print()


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load non-empty KEY=VALUE pairs from a .env file into os.environ."""
    path = env_path or Path(__file__).resolve().parent.parent / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and value:
            os.environ.setdefault(key, value)


def main() -> None:
    _load_dotenv()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    demonstrate_char_vs_byte_length()

    train_stats, train_samples = inspect_split("train", TRAIN_DOCS, seed=SEED)
    val_stats, val_samples = inspect_split("validation", VAL_DOCS, seed=SEED)

    print_stats(train_stats)
    print_stats(val_stats)

    inspect_raw_stories(train_samples, split="train")
    inspect_raw_stories(val_samples, split="validation")


if __name__ == "__main__":
    main()
