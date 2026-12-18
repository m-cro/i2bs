"""Superflat world writer: a .zip holding a Minecraft save folder with the build
already standing in it, facing the spawn point.

The save is written in the 1.21.9 layout (WORLD_DATA_VERSION, the first release with
shelves): one level.dat holding everything, and Anvil region files under region/.
Minecraft 26.1 moved parts of level.dat into files of their own and moved the region
folders, so 26.x opens this world through "Upgrade and Play", Mojang's own upgrade of
old saves, rather than through a hand-written copy of the newer layout. The field names
below were checked against those upgrades (the data and file fixes in the 26.4 jar):
WorldSpawnDataFix, GameRuleRegistryFix, LevelDatDifficultyFix, DayTimeToClockFix and
LevelDatToSavedDataPreparationFix all read what's written here.

Chunks are written whole (status full) with only blocks, biomes and block entities:
the game works out their light (isLightOn 0) and heightmaps when it loads them. Every
other chunk is generated as the same superflat ground.
"""

from __future__ import annotations

import gzip
import io
import math
import struct
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import (
    SHELF_BLOCKSTATE_PROPERTIES,
    TAG_COMPOUND,
    TAG_STRING,
    block_woods,
    make_shelf_payload_builder,
    nbt_byte,
    nbt_compound,
    nbt_float,
    nbt_int,
    nbt_int_array,
    nbt_list,
    nbt_long,
    nbt_long_array_raw,
    nbt_str_payload,
    nbt_string,
    shelf_block_name,
)

WORLD_DATA_VERSION = 4554  # Minecraft 1.21.9; newer versions upgrade it on opening
WORLD_VERSION_NAME = "1.21.9"
ANVIL_VERSION = 19133

# Bottom up, as in the game's own default superflat preset: the build stands on the grass.
FLAT_LAYERS = (("minecraft:bedrock", 1), ("minecraft:dirt", 2), ("minecraft:grass_block", 1))
MIN_Y = -64
GROUND_Y = MIN_Y + sum(h for _, h in FLAT_LAYERS)  # first block above the grass: -60
BUILD_Z = 0  # the wall's own row; its banners face south (+z), towards the spawn point
EYE_HEIGHT = 1.62

_BLOCK_STATES_ORDER = ("minecraft:air",) + tuple(b for b, _ in FLAT_LAYERS)
_STATE_PROPERTIES = {"minecraft:grass_block": {"snowy": "false"}}


def _block_state(name: str, props: dict | None) -> bytes:
    body = nbt_string("Name", name)
    if props:
        body += nbt_compound("Properties", [nbt_string(k, v) for k, v in props.items()])
    return body + b"\x00"


def _pack_section(indices: np.ndarray, bits: int) -> bytes:
    """Chunk-section packing: whole entries per long (none spans two), lowest bits first."""
    per = 64 // bits
    n = -(-len(indices) // per)
    padded = np.zeros(n * per, dtype=np.uint64)
    padded[: len(indices)] = indices
    lanes = padded.reshape(n, per) << (np.arange(per, dtype=np.uint64) * np.uint64(bits))
    return np.bitwise_or.reduce(lanes, axis=1).astype(">u8").tobytes()


def _section(sy: int, blocks: np.ndarray, states: list[bytes]) -> bytes:
    """`blocks` is (16, 16, 16) [y][z][x] of indices into `states`."""
    used, local = np.unique(blocks.reshape(-1), return_inverse=True)
    block_states = nbt_list("palette", TAG_COMPOUND, [states[i] for i in used])
    if len(used) > 1:
        bits = max(4, math.ceil(math.log2(len(used))))
        data = _pack_section(local.astype(np.uint64), bits)
        block_states += nbt_long_array_raw("data", len(data) // 8, data)
    biomes = nbt_list("palette", TAG_STRING, [nbt_str_payload("minecraft:plains")])
    return (
        nbt_byte("Y", sy)
        + nbt_compound("block_states", block_states)
        + nbt_compound("biomes", biomes)
        + b"\x00"
    )


def _region_bytes(chunks: dict[tuple[int, int], bytes], now: int) -> tuple[bytes, dict[str, bytes]]:
    """An Anvil .mca file from {(local x, local z): zlib-compressed chunk NBT}. A chunk
    too big for the file (over 255 sectors) goes in an external c.<x>.<z>.mcc file, as the
    game does itself; those come back keyed by their file name, minus the chunk origin."""
    locations = bytearray(4096)
    stamps = bytearray(4096)
    body = bytearray()
    external = {}
    sector = 2
    for (lx, lz), data in sorted(chunks.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        slot = 4 * (lx + 32 * lz)
        if len(data) + 5 > 255 * 4096:
            external[(lx, lz)] = data
            payload = struct.pack(">IB", 1, 2 | 128)
        else:
            payload = struct.pack(">IB", len(data) + 1, 2) + data
        count = -(-len(payload) // 4096)
        payload += bytes(count * 4096 - len(payload))
        locations[slot:slot + 4] = struct.pack(">I", (sector << 8) | count)
        stamps[slot:slot + 4] = struct.pack(">I", now)
        body += payload
        sector += count
    return bytes(locations) + bytes(stamps) + bytes(body), external


def spawn_for(cols: int, rows: int) -> tuple[tuple[int, int, int], float, float]:
    """Where a new player appears, ((x, y, z), yaw, pitch): south of the wall, far enough
    back to see all of it, facing north and looking at its middle."""
    distance = max(8, math.ceil(max(0.75 * rows, 0.45 * cols)) + 2)
    look_up = (rows / 2) - EYE_HEIGHT
    pitch = -math.degrees(math.atan2(look_up, distance + 0.5))
    return (0, GROUND_Y, BUILD_Z + distance), 180.0, round(pitch, 1)


def _level_dat(name: str, spawn: tuple, yaw: float, pitch: float, now_ms: int) -> bytes:
    flat = nbt_compound("settings", [
        nbt_list("layers", TAG_COMPOUND, [
            nbt_string("block", block) + nbt_int("height", height) + b"\x00" for block, height in FLAT_LAYERS
        ]),
        nbt_string("biome", "minecraft:plains"),
        nbt_byte("lakes", 0),
        nbt_byte("features", 0),
        nbt_list("structure_overrides", TAG_STRING, []),
    ])
    dimensions = nbt_compound("dimensions", [
        nbt_compound("minecraft:overworld", [
            nbt_string("type", "minecraft:overworld"),
            nbt_compound("generator", [nbt_string("type", "minecraft:flat"), flat]),
        ]),
        nbt_compound("minecraft:the_nether", [
            nbt_string("type", "minecraft:the_nether"),
            nbt_compound("generator", [
                nbt_string("type", "minecraft:noise"),
                nbt_string("settings", "minecraft:nether"),
                nbt_compound("biome_source", [nbt_string("type", "minecraft:multi_noise"), nbt_string("preset", "minecraft:nether")]),
            ]),
        ]),
        nbt_compound("minecraft:the_end", [
            nbt_string("type", "minecraft:the_end"),
            nbt_compound("generator", [
                nbt_string("type", "minecraft:noise"),
                nbt_string("settings", "minecraft:end"),
                nbt_compound("biome_source", [nbt_string("type", "minecraft:the_end")]),
            ]),
        ]),
    ])
    # A gallery: always midday and clear, nothing spawning, and new players land exactly
    # on the spawn point (respawn radius 0) rather than somewhere near it.
    rules = {
        "doDaylightCycle": "false", "doWeatherCycle": "false", "doMobSpawning": "false",
        "doPatrolSpawning": "false", "doTraderSpawning": "false", "doInsomnia": "false",
        "spawnRadius": "0",
    }
    data = [
        nbt_int("DataVersion", WORLD_DATA_VERSION),
        nbt_int("version", ANVIL_VERSION),
        nbt_compound("Version", [
            nbt_int("Id", WORLD_DATA_VERSION), nbt_string("Name", WORLD_VERSION_NAME),
            nbt_string("Series", "main"), nbt_byte("Snapshot", 0),
        ]),
        nbt_string("LevelName", name),
        nbt_int("GameType", 1),  # creative
        nbt_byte("hardcore", 0),
        nbt_byte("Difficulty", 0),  # peaceful
        nbt_byte("DifficultyLocked", 0),
        nbt_byte("allowCommands", 1),
        nbt_byte("initialized", 1),
        nbt_long("LastPlayed", now_ms),
        nbt_long("Time", 0),
        nbt_long("DayTime", 6000),
        nbt_byte("raining", 0), nbt_int("rainTime", 0),
        nbt_byte("thundering", 0), nbt_int("thunderTime", 0),
        nbt_int("clearWeatherTime", 0),
        nbt_byte("WasModded", 0),
        nbt_compound("spawn", [
            nbt_string("dimension", "minecraft:overworld"),
            nbt_int_array("pos", list(spawn)),
            nbt_float("yaw", yaw),
            nbt_float("pitch", pitch),
        ]),
        nbt_compound("GameRules", [nbt_string(k, v) for k, v in rules.items()]),
        nbt_compound("DataPacks", [
            nbt_list("Enabled", TAG_STRING, [nbt_str_payload("vanilla")]),
            nbt_list("Disabled", TAG_STRING, []),
        ]),
        nbt_list("enabled_features", TAG_STRING, [nbt_str_payload("minecraft:vanilla")]),
        nbt_compound("WorldGenSettings", [
            nbt_long("seed", 0),
            nbt_byte("generate_features", 0),
            nbt_byte("bonus_chest", 0),
            dimensions,
        ]),
    ]
    raw = b"\x0a\x00\x00" + nbt_compound("Data", data) + b"\x00"
    return gzip.compress(raw, compresslevel=6)


def world_regions(grid: SlotGrid, wood: str, now: int | None = None) -> dict[str, bytes]:
    """The region files ({"r.X.Z.mca" or an external "c.X.Z.mcc": bytes}) holding `grid`,
    centred on x = 0, standing on the ground at z = BUILD_Z."""
    now = int(time.time()) if now is None else now
    cols, rows = grid.block_cols, grid.block_rows
    woods, wood_idx = block_woods(grid, wood)
    states = [_block_state(b, _STATE_PROPERTIES.get(b)) for b in _BLOCK_STATES_ORDER]
    first_shelf = len(states)
    states += [_block_state(shelf_block_name(w), SHELF_BLOCKSTATE_PROPERTIES) for w in woods]
    shelf_of = np.asarray(wood_idx, dtype=np.int64) + first_shelf  # [image row][col]

    x0 = -(cols // 2)
    top_y = GROUND_Y + rows - 1
    sections_y = range(MIN_Y >> 4, (top_y >> 4) + 1)
    build_shelf_body = make_shelf_payload_builder(grid.entries)
    id_tag = nbt_string("id", "minecraft:shelf")
    keep_packed = nbt_byte("keepPacked", 0)
    cz = BUILD_Z >> 4
    lz = BUILD_Z & 15

    regions: dict[tuple[int, int], dict[tuple[int, int], bytes]] = {}
    for cx in range((x0) >> 4, ((x0 + cols - 1) >> 4) + 1):
        column = np.zeros((len(sections_y) * 16, 16, 16), dtype=np.int64)  # [y - MIN_Y][z][x]
        y = 0
        for i, (_, height) in enumerate(FLAT_LAYERS, start=1):
            column[y:y + height] = i
            y += height
        entities = []
        for lx in range(16):
            col = cx * 16 + lx - x0
            if not 0 <= col < cols:
                continue
            x = cx * 16 + lx
            # image row 0 is the top of the wall
            column[GROUND_Y - MIN_Y:GROUND_Y - MIN_Y + rows, lz, lx] = shelf_of[::-1, col]
            base = col * SLOTS_PER_BLOCK_WIDTH
            for row in range(rows):
                e = grid.entries[row]
                entities.append(
                    id_tag + nbt_int("x", x) + nbt_int("y", top_y - row) + nbt_int("z", BUILD_Z)
                    + build_shelf_body(e[base], e[base + 1], e[base + 2])
                    + keep_packed + b"\x00"
                )
        sections = [_section(sy, column[i * 16:(i + 1) * 16], states) for i, sy in enumerate(sections_y)]
        chunk = (
            nbt_int("DataVersion", WORLD_DATA_VERSION)
            + nbt_int("xPos", cx) + nbt_int("yPos", MIN_Y >> 4) + nbt_int("zPos", cz)
            + nbt_string("Status", "minecraft:full")
            + nbt_long("LastUpdate", 0) + nbt_long("InhabitedTime", 0)
            + nbt_byte("isLightOn", 0)
            + nbt_list("sections", TAG_COMPOUND, sections)
            + nbt_list("block_entities", TAG_COMPOUND, entities)
            + nbt_list("block_ticks", TAG_COMPOUND, [])
            + nbt_list("fluid_ticks", TAG_COMPOUND, [])
            + nbt_compound("structures", [nbt_compound("References", []), nbt_compound("starts", [])])
        )
        raw = b"\x0a\x00\x00" + chunk + b"\x00"
        regions.setdefault((cx >> 5, cz >> 5), {})[(cx & 31, cz & 31)] = zlib.compress(raw, 6)

    files = {}
    for (rx, rz), chunks in regions.items():
        mca, external = _region_bytes(chunks, now)
        files[f"r.{rx}.{rz}.mca"] = mca
        for (lx_, lz_), data in external.items():
            files[f"c.{rx * 32 + lx_}.{rz * 32 + lz_}.mcc"] = data
    return files


def write_world(grid: SlotGrid, wood: str, path: Path, name: str = "Banner wall", icon=None) -> None:
    """A .zip of one save folder, `name`, to unzip into Minecraft's saves folder.
    `icon`: an optional PIL image for the world list (cut to a 64 x 64 square)."""
    folder = _folder_name(name)
    now = time.time()
    spawn, yaw, pitch = spawn_for(grid.block_cols, grid.block_rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr(f"{folder}/level.dat", _level_dat(name, spawn, yaw, pitch, int(now * 1000)))
        for fname, data in world_regions(grid, wood, int(now)).items():
            z.writestr(f"{folder}/region/{fname}", data)
        if icon is not None:
            z.writestr(f"{folder}/icon.png", _icon_png(icon))


def _folder_name(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in " -_()" else "_" for c in name).strip(" .")
    return keep[:60] or "Banner wall"


def _icon_png(image) -> bytes:
    from PIL import Image, ImageOps
    icon = ImageOps.fit(image.convert("RGB"), (64, 64), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    icon.save(buf, "PNG", optimize=True)
    return buf.getvalue()
