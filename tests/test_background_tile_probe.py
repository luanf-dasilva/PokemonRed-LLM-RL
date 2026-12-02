import unittest
import numpy as np

from pokemon_game.background_tile_probe import capture_background, spatial_pyramid
from pokemon_game.state_encoder import MAP_ID, X_COORD, Y_COORD


class FakeTileMap:
    def __getitem__(self, point):
        x, y = point
        return y * 32 + x


class FakeBoy:
    def __init__(self):
        self.memory = bytearray(65536)
        self.memory[0xFF43], self.memory[0xFF42], self.memory[0xFF40] = 248, 248, 0x18
        self.memory[MAP_ID], self.memory[X_COORD], self.memory[Y_COORD] = 3, 4, 5
        self.frame_count = 42
        self.tilemap_background = FakeTileMap()


class TileProbeTests(unittest.TestCase):
    def test_scroll_wrapping_and_context_without_advancing(self):
        boy = FakeBoy()
        tiles, info = capture_background(boy)
        self.assertEqual(tiles.shape, (19, 21))
        self.assertEqual(int(tiles[0, 0]), 1023)
        self.assertEqual(int(tiles[0, 1]), 992)
        self.assertEqual(int(tiles[1, 0]), 31)
        self.assertEqual(info['map_id'], 3)
        self.assertTrue(info['same_frame_counter'])
        self.assertIsNone(info['synchronized_with_game_logic'])
        self.assertEqual(boy.frame_count, 42)

    def test_spatial_regions_retain_layout(self):
        a = np.zeros((9, 9), dtype=np.uint8)
        b = a.copy()
        a[:3, :3], b[-3:, -3:] = 1, 1
        self.assertNotEqual(spatial_pyramid(a), spatial_pyramid(b))
        with self.assertRaises(ValueError):
            spatial_pyramid(np.zeros((2, 2)))


if __name__ == '__main__':
    unittest.main()
