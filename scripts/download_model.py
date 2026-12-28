"""Fetch only the two pinned, checksummed files required for local CPU inference."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from app.clients.embedder import FILES, MODEL, REVISION, verify
from app.core.config import Settings


def main() -> None:
    directory = Settings().embedding_model_dir
    directory.mkdir(parents=True, exist_ok=True)
    for remote, expected in FILES.items():
        target = directory / Path(remote).name
        if target.exists():
            verify(target, expected)
            continue
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{remote}"
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=90) as reply,
                temp.open("wb") as output,
            ):
                reply.raise_for_status()
                for block in reply.iter_bytes():
                    output.write(block)
            verify(temp, expected)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Verified {MODEL} at {REVISION} in {directory}")


if __name__ == "__main__":
    main()
