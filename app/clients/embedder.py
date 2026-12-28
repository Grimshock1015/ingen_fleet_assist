"""CPU inference for the official MiniLM ONNX export and a weight-free test double."""

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSIONS = 384
# Upstream model and tokenizer are Apache-2.0. No source text is sent off the machine.
VOCAB_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": VOCAB_SHA256,
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {path.name}")


class Embedder(Protocol):
    name: str
    version: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class StubEmbedder:
    """Deterministic feature hashing for tests. Never used as a production fallback."""

    name = "stub"
    version = "1"

    def encode(self, texts: list[str]) -> list[list[float]]:
        result = []
        for text in texts:
            values = np.zeros(DIMENSIONS, dtype=np.float32)
            for token in re.findall(r"\w+", text.casefold()) or [text]:
                bucket = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest())
                values[bucket % DIMENSIONS] += 1
            result.append((values / np.linalg.norm(values)).tolist())
        return result


class MiniLM:
    name = MODEL
    version = REVISION

    def __init__(self, directory: Path) -> None:
        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer

        for remote, digest in FILES.items():
            verify(directory / Path(remote).name, digest)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch = self.tokenizer.encode_batch(texts)
        mask = np.asarray([t.attention_mask for t in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([t.ids for t in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([t.type_ids for t in batch], dtype=np.int64),
        }
        hidden = np.asarray(self.session.run(["last_hidden_state"], inputs)[0])
        # Mean-pool non-padding tokens, then normalize for cosine search.
        weights = mask[:, :, None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        normalized = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return list(normalized.tolist())
