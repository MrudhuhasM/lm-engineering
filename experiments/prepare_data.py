"""Tokenize streaming TinyStories subsets and persist them as 1D uint16 NumPy arrays."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

DATASET_NAME = "roneneldan/TinyStories"
TOKENIZER_PATH = Path("artifacts/tokenizer_4096.json")
EOT_TOKEN = "<|endoftext|>"

TRAIN_DOCS = 20_000
VAL_DOCS = 1_000
SEED = 42
SHUFFLE_BUFFER_SIZE = 10_000

TRAIN_OUTPUT = Path("data/train.npy")
VAL_OUTPUT = Path("data/validation.npy")

# Vocab size is 4,096 (IDs 0..4095); uint16 (0..65,535) is the smallest fitting dtype.
STORAGE_DTYPE = np.uint16
BOUNDARY_WINDOW = 20


def tokenize_split(
    tokenizer: Tokenizer,
    eot_id: int,
    split: str,
    num_docs: int,
    output_path: Path,
    seed: int = SEED,
    buffer_size: int = SHUFFLE_BUFFER_SIZE,
) -> tuple[int, float]:
    """Stream, tokenize independently, append EOT, concatenate, and save a split."""
    dataset = load_dataset(DATASET_NAME, split=split, streaming=True)
    subset = dataset.shuffle(seed=seed, buffer_size=buffer_size).take(num_docs)

    start_time = time.perf_counter()
    token_ids: list[int] = []
    doc_count = 0

    for example in subset:
        encoding = tokenizer.encode(example["text"])
        token_ids.extend(encoding.ids)
        token_ids.append(eot_id)
        doc_count += 1

    tokens = np.array(token_ids, dtype=STORAGE_DTYPE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, tokens)
    duration_sec = time.perf_counter() - start_time

    return doc_count, duration_sec


def verify_split(
    tokenizer: Tokenizer,
    eot_id: int,
    split: str,
    num_docs: int,
    output_path: Path,
    duration_sec: float,
) -> None:
    """Reload a saved .npy split and print verification diagnostics."""
    arr = np.load(output_path)
    if arr.ndim != 1:
        raise AssertionError(f"Expected 1D array for {split}, got shape {arr.shape}")

    file_bytes = output_path.stat().st_size
    min_id = int(arr.min())
    max_id = int(arr.max())
    eot_positions = np.flatnonzero(arr == eot_id)
    eot_count = int(len(eot_positions))

    print("=" * 72)
    print(f"Split Verification: {split} ({output_path})")
    print("=" * 72)
    print(f"Documents           : {num_docs:,}")
    print(f"Total tokens        : {arr.size:,}")
    print(f"Avg tokens / doc    : {arr.size / num_docs:,.2f}")
    print(f"Array shape         : {arr.shape}")
    print(f"Array dtype         : {arr.dtype}")
    print(
        f"Storage size        : {file_bytes:,} bytes ({file_bytes / (1024 * 1024):.2f} MiB) "
        f"[array nbytes: {arr.nbytes:,}]"
    )
    print(f"Min / Max token ID  : {min_id} / {max_id}")
    print(f"EOT token count     : {eot_count:,} (token={EOT_TOKEN!r}, id={eot_id})")
    print(f"Elapsed time        : {duration_sec:.2f}s")

    if eot_count > 0:
        boundary_idx = int(eot_positions[0])
        start = max(0, boundary_idx - BOUNDARY_WINDOW)
        end = min(arr.size, boundary_idx + BOUNDARY_WINDOW + 1)
        window_ids = arr[start:end].tolist()
        decoded_boundary = tokenizer.decode(window_ids, skip_special_tokens=False)
        print(f"\nDecoded boundary sample (indices {start}..{end - 1}, EOT at {boundary_idx}):")
        print(f"  repr: {decoded_boundary!r}")
        print(f"  text:\n{decoded_boundary}")
    print()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    vocab_size = tokenizer.get_vocab_size()
    max_dtype_val = np.iinfo(STORAGE_DTYPE).max
    if vocab_size - 1 > max_dtype_val:
        raise ValueError(
            f"Vocab size {vocab_size} exceeds {STORAGE_DTYPE.__name__} max ({max_dtype_val})."
        )

    eot_id = tokenizer.token_to_id(EOT_TOKEN)
    if eot_id is None:
        raise ValueError(f"Special token {EOT_TOKEN!r} not found in {TOKENIZER_PATH}.")

    splits = [
        ("train", TRAIN_DOCS, TRAIN_OUTPUT),
        ("validation", VAL_DOCS, VAL_OUTPUT),
    ]

    for split, num_docs, output_path in splits:
        actual_docs, duration_sec = tokenize_split(
            tokenizer=tokenizer,
            eot_id=eot_id,
            split=split,
            num_docs=num_docs,
            output_path=output_path,
        )
        verify_split(
            tokenizer=tokenizer,
            eot_id=eot_id,
            split=split,
            num_docs=actual_docs,
            output_path=output_path,
            duration_sec=duration_sec,
        )


if __name__ == "__main__":
    main()
