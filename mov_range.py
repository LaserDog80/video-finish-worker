"""Explicit limited-range tags for the worker's own staged, non-fragmented MOVs."""
from pathlib import Path


def _box(file, offset, limit, kind):
    """Return start, payload start and end without reading video packets."""
    while offset + 8 <= limit:
        file.seek(offset)
        header = file.read(8)
        length = int.from_bytes(header[:4], "big")
        prefix = 8
        if length == 1:
            length = int.from_bytes(file.read(8), "big")
            prefix = 16
        if length < prefix or offset + length > limit:
            break
        if header[4:] == kind:
            return offset, offset + prefix, offset + length
        offset += length
    raise ValueError(f"Missing or invalid MOV atom {kind!r}")


def mark_limited(path: Path) -> None:
    """Convert the first video track's BT.709 nclc to nclx before publication."""
    with path.open("r+b") as file:
        size = file.seek(0, 2)
        movie = _box(file, 0, size, b"moov")
        if movie[2] != size or movie[2] - movie[0] > 128 * 1024**2:
            raise ValueError("Expected a trailing MOV index of at most 128 MiB")
        chain = [movie]
        for kind in (b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"apch", b"colr"):
            _, start, end = chain[-1]
            skip = {b"apch": 8, b"colr": 78}.get(kind, 0)
            chain.append(_box(file, start + skip, end, kind))

        # Build the replacement index in memory. All media offsets stay fixed.
        base = movie[0]
        file.seek(base)
        index = bytearray(file.read())
        _, start, end = chain[-1]
        payload = index[start-base:end-base]
        codes = b"\x00\x01" * 3
        if payload == b"nclx" + codes + b"\x00":
            return
        if payload != b"nclc" + codes:
            raise ValueError("Expected a BT.709 ProRes HQ master without a conflicting range tag")
        index[start-base:end-base] = b"nclx" + codes + b"\x00"
        for position, data, stop in chain:
            width = 8 if data - position == 16 else 4
            field = position - base + (8 if width == 8 else 0)
            index[field:field+width] = (stop - position + 1).to_bytes(width, "big")
        file.seek(base)
        file.write(index)
