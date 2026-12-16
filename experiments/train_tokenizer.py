"""Train a baseline Byte-Level BPE tokenizer on a streaming TinyStories subset."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATASET_NAME = "roneneldan/TinyStories"
SPLIT = "train"
TRAIN_DOCS = 20_000
SEED = 42
SHUFFLE_BUFFER_SIZE = 10_000
BATCH_SIZE = 1_000

VOCAB_SIZE = 4_096
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ["<|endoftext|>"]
EOT_TOKEN = "<|endoftext|>"
OUTPUT_PATH = Path("artifacts/tokenizer_4096.json")

VERIFICATION_SAMPLES = [
    "Once upon a time, there was a little girl.",
    "Hello world",
    "Hello  world",
    " Hello world\n",
    "నమస్కారం",
    "你好，世界",
    "Hello 🌍",
    "1234567890",
]


def batch_iterator(
    num_docs: int = TRAIN_DOCS,
    seed: int = SEED,
    buffer_size: int = SHUFFLE_BUFFER_SIZE,
    batch_size: int = BATCH_SIZE,
) -> Iterator[list[str]]:
    """Yield batches of raw story strings from the reproducible TinyStories subset."""
    dataset = load_dataset(DATASET_NAME, split=SPLIT, streaming=True)
    subset = dataset.shuffle(seed=seed, buffer_size=buffer_size).take(num_docs)

    batch: list[str] = []
    for example in subset:
        batch.append(example["text"])
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_tokenizer() -> tuple[Tokenizer, trainers.BpeTrainer]:
    """Configure a Byte-Level BPE tokenizer and trainer with full 256-byte alphabet."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    return tokenizer, trainer


def verify_round_trip(tokenizer: Tokenizer, samples: list[str]) -> bool:
    """Verify decode(encode(x)) == x on all test samples and print diagnostics."""
    print("=" * 72)
    print("Round-Trip Verification")
    print("=" * 72)

    all_exact = True
    for text in samples:
        encoding = tokenizer.encode(text)
        decoded = tokenizer.decode(encoding.ids)
        is_exact = decoded == text
        all_exact = all_exact and is_exact

        utf8_bytes = len(text.encode("utf-8"))
        print(f"Original   : {text!r}")
        print(f"UTF-8 bytes: {utf8_bytes}")
        print(f"Tokens     : {encoding.tokens}")
        print(f"Token IDs  : {encoding.ids}")
        print(f"Num tokens : {len(encoding.ids)}")
        print(f"Decoded    : {decoded!r}")
        print(f"Exact match: {is_exact}")
        print("-" * 72)

    return all_exact


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    tokenizer, trainer = build_tokenizer()

    start_time = time.perf_counter()
    tokenizer.train_from_iterator(
        batch_iterator(),
        trainer=trainer,
        length=TRAIN_DOCS,
    )
    duration_sec = time.perf_counter() - start_time

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUTPUT_PATH))

    vocab_size = tokenizer.get_vocab_size()
    eot_id = tokenizer.token_to_id(EOT_TOKEN)

    print("=" * 72)
    print("Training Summary")
    print("=" * 72)
    print(f"Saved tokenizer  : {OUTPUT_PATH}")
    print(f"Vocabulary size  : {vocab_size:,}")
    print(f"Training time    : {duration_sec:.2f}s")
    print(f"{EOT_TOKEN} ID : {eot_id}")
    print()

    all_exact = verify_round_trip(tokenizer, VERIFICATION_SAMPLES)
    if not all_exact:
        raise AssertionError("Round-trip invariant decode(encode(x)) == x failed!")


if __name__ == "__main__":
    main()

    print(f"\nThe Tokenizer is saved at : {OUTPUT_PATH}")
    print("Done!")
