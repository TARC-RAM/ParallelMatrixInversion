"""Generate the immutable PMINV001 matrix suite and its content manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

MAGIC = b"PMINV001"
HEADER = struct.Struct("<8sII")
SIZES = (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160,
         192, 224, 256, 320, 384, 448, 512, 768)
LARGE = (1024, 2048, 3072, 4096)


def suite(smoke=False):
    if smoke:
        return [(n, 1) for n in (8, 32, 320)]
    return [(n, i) for n in SIZES for i in range(1, 5)] + [(n, 1) for n in LARGE]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate(output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"{manifest} already exists; use a fresh output directory")

    entries = []
    for n, variant in suite(smoke):
        dataset_id = f"n{n:04d}-{variant}"
        seed = 2103000 + n * 10 + variant
        path = output / f"{dataset_id}.bin"
        temporary = path.with_suffix(".tmp")
        rng = np.random.PCG64(seed)
        with temporary.open("wb") as stream:
            stream.write(HEADER.pack(MAGIC, n, seed))
            for start in range(0, n, 64):
                rows = min(64, n - start)
                row = np.arange(rows)
                # Map the documented PCG64 raw stream, not a distribution-specific sampler.
                values = (rng.random_raw(rows * n) % 11).astype(np.int16).reshape(rows, n) - 5
                values[row, start + row] = 0
                values[row, start + row] = np.abs(values).sum(axis=1) + 1
                stream.write(values.astype("<f8").tobytes(order="C"))
        temporary.replace(path)
        entries.append(dict(dataset_id=dataset_id, dimension=n, seed=seed,
                            path=path.name, size_bytes=path.stat().st_size, sha256=digest(path)))
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(format=MAGIC.decode(), smoke=smoke, datasets=entries),
                                    indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets/full"))
    parser.add_argument("--smoke", action="store_true", help="generate only 8, 32 and 320")
    args = parser.parse_args()
    if args.smoke and args.output == Path("datasets/full"):
        parser.error("specify a separate --output directory for smoke datasets")
    try:
        entries = generate(args.output, args.smoke)
    except OSError as error:
        parser.exit(1, f"{error}\n")
    print(f"Generated {len(entries)} datasets ({sum(e['size_bytes'] for e in entries):,} bytes): "
          f"{args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
