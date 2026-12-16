"""Create local development settings without displaying or overwriting secrets."""

import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    settings = template.replace(
        "POSTGRES_PASSWORD=\n", f"POSTGRES_PASSWORD={secrets.token_hex(24)}\n"
    )
    target = ROOT / ".env"
    try:
        with target.open("x", encoding="utf-8") as file:
            file.write(settings)
    except FileExistsError:
        print("Keeping the existing .env.")
        return
    target.chmod(0o600)
    print("Created .env for local development.")


if __name__ == "__main__":
    main()
