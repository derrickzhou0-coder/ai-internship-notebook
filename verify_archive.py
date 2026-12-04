"""Check the byte-level fingerprints, Python syntax and inventory of the saved test sources."""
import ast
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent / "operator-tests"
    entries = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in entries:
            raise SystemExit(f"Duplicate entry: {name}")
        entries[name] = digest
    actual = {p.relative_to(root).as_posix(): p for p in root.rglob("*.py")}
    if not actual or actual.keys() != entries.keys():
        raise SystemExit(f"Inventory differs: {sorted(actual.keys() ^ entries.keys())}")
    for name, path in sorted(actual.items()):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entries[name]:
            raise SystemExit(f"Changed source: {name}")
        ast.parse(data, filename=name)
    print(f"{len(actual)} source files verified (SHA-256 and Python syntax).")


if __name__ == "__main__":
    main()
