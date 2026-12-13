#!/usr/bin/env python3
"""Pack centred SDF8 grids of the same mesh into one sparse brick pyramid."""

import argparse
import struct
from pathlib import Path

TILE_CELLS = 4
TILE_SIDE = TILE_CELLS + 1


def pack_level(side, samples):
    if side < 5 or side > 129 or (side - 1) % TILE_CELLS or len(samples) != side**3:
        raise ValueError(f"invalid {side}³ source grid")
    tiles = (side - 1) // TILE_CELLS
    directory = bytearray()
    pages = bytearray()
    shared = {}
    for z in range(tiles):
        for y in range(tiles):
            for x in range(tiles):
                rows = bytearray()
                for dz in range(TILE_SIDE):
                    for dy in range(TILE_SIDE):
                        row = x * TILE_CELLS + side * (
                            y * TILE_CELLS + dy + side * (z * TILE_CELLS + dz)
                        )
                        rows.extend(samples[row : row + TILE_SIDE])
                page = bytes(rows)
                if page == bytes([254]) * len(page):
                    entry = 0
                elif page == bytes(len(page)):
                    entry = 1
                else:
                    entry = shared.get(page)
                    if entry is None:
                        entry = 2 + len(pages) // TILE_SIDE**3
                        shared[page] = entry
                        pages.extend(page)
                directory.extend(struct.pack("<H", entry))
    return struct.pack("<HH", side, len(pages) // TILE_SIDE**3) + directory + pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("levels", nargs="+", help="finest-first SIDE:INPUT.sdf8 files")
    args = parser.parse_args()
    levels = [(int(side), Path(path)) for side, path in (item.split(":", 1) for item in args.levels)]
    if not 1 <= len(levels) <= 6 or any(a != 2 * b - 1 for (a, _), (b, _) in zip(levels, levels[1:])):
        parser.error("supply one to six nested grids, halving the cell count at each level")
    data = b"SDFB" + struct.pack("<B3x", len(levels))
    for side, path in levels:
        data += pack_level(side, path.read_bytes())
    args.output.write_bytes(data)


if __name__ == "__main__":
    main()
