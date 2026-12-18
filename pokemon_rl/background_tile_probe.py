"""Read-only background tile probe; not a novelty reward or sync detector."""
from collections import Counter

import numpy as np

from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


def capture_background(pyboy, *, tileset_id=None):
    """Capture a 21x19 scroll-aligned tile window, with provenance/context.

    Includes one extra row/column even at zero sub-tile scroll. This is VRAM's
    current background map, not a guarantee that the rendered screen has caught
    up with game logic. Sprites and the separate window map are excluded; text
    can still be written into the background tile map.
    """
    memory = pyboy.memory
    first_frame = getattr(pyboy, 'frame_count', None)
    scy, scx, lcdc = int(memory[0xFF42]), int(memory[0xFF43]), int(memory[0xFF40])
    tilemap = pyboy.tilemap_background
    x0, y0 = scx // 8, scy // 8
    tiles = np.array([[int(tilemap[(x0 + x) % 32, (y0 + y) % 32]) for x in range(21)]
                      for y in range(19)], dtype=np.uint16)
    last_frame = getattr(pyboy, 'frame_count', None)
    context = {'map_id': int(memory[MAP_ID]), 'x': int(memory[X_COORD]), 'y': int(memory[Y_COORD]),
               'battle_flag': int(memory[BATTLE_FLAG]), 'tileset_id': tileset_id,
               'scx': scx, 'scy': scy, 'pixel_offset_x': scx % 8, 'pixel_offset_y': scy % 8,
               'lcdc': lcdc, 'background_map_select_bit': (lcdc >> 3) & 1,
               'tile_data_select_bit': (lcdc >> 4) & 1,
               'frame_before': first_frame, 'frame_after': last_frame,
               'same_frame_counter': first_frame == last_frame if first_frame is not None and last_frame is not None else None,
               'synchronized_with_game_logic': None}
    return tiles, context


def spatial_pyramid(tiles):
    """Sparse tile-frequency histograms for nine ordered image regions."""
    arr = np.asarray(tiles)
    if arr.ndim != 2 or min(arr.shape) < 3 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError('Expected a 2-D integer tile map of at least 3x3')
    result = []
    for row_band in np.array_split(arr, 3, axis=0):
        for region in np.array_split(row_band, 3, axis=1):
            counts = Counter(int(x) for x in region.ravel())
            result.append({'height': int(region.shape[0]), 'width': int(region.shape[1]),
                           'tile_counts': {str(k): v for k, v in sorted(counts.items())}})
    return result
