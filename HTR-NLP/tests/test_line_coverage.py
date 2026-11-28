import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from page_segmentation_loose import _polygon_crop, find_line_polygons
from trocr_page_decode import decode_page_lines


class LineCoverage(unittest.TestCase):
    def test_faint_short_line_between_dark_body_lines(self):
        image = Image.new('RGB', (500, 280), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 2, 499, 24), fill=(50,) * 3)
        draw.rectangle((0, 255, 499, 277), fill=(50,) * 3)
        for y, xs, gray in [
            (65, range(40, 451, 11), 30),
            (98, range(370, 452, 9), 210),
            (126, range(40, 451, 11), 30),
            (158, range(40, 451, 11), 30),
        ]:
            for x in xs:
                draw.rectangle((x, y, x + 4, y + 5), fill=(gray,) * 3)

        lines = [_polygon_crop(image, polygon) for polygon in find_line_polygons(image)]
        self.assertEqual(len(lines), 4)
        for ((left, top, right, bottom), crop), y in zip(lines, [65, 98, 126, 158]):
            self.assertTrue(left <= 372 < right and top <= y + 2 < bottom)
            self.assertLess(crop.getpixel((372 - left, y + 2 - top))[0], 255)
        self.assertTrue(all(a[0][3] <= b[0][1] for a, b in zip(lines, lines[1:])))

    def test_bright_strip_outside_scan_frame(self):
        image = Image.new('RGB', (410, 290), (50,) * 3)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 409, 0), fill='white')
        draw.rectangle((0, 289, 409, 289), fill='white')
        draw.rectangle((15, 23, 394, 260), fill=(230,) * 3)
        for y in (60, 100, 150):
            for x in range(40, 350, 11):
                draw.rectangle((x, y, x + 4, y + 5), fill=(30,) * 3)

        polygons = find_line_polygons(image)
        self.assertEqual(len(polygons), 3)
        self.assertTrue(all(23 < y < 260 for polygon in polygons for _, y in polygon))


class PageDecoding(unittest.TestCase):
    def test_retries_only_capped_line_and_keeps_batch_order(self):
        calls = []

        def generate(images, *, max_new_tokens, **kwargs):
            calls.append((images.tolist(), max_new_tokens))
            if max_new_tokens == 3:
                return np.array([[2, 10, 2, 1], [2, 11, 12, 2]])
            return np.array([[2, 11, 12, 13, 2]])

        model = SimpleNamespace(generate=generate,
                                config=SimpleNamespace(decoder=SimpleNamespace(max_position_embeddings=6)),
                                generation_config=SimpleNamespace(pad_token_id=1))
        processor = SimpleNamespace(batch_decode=lambda rows, **kwargs: [
            ' '.join(str(token) for token in row if token > 2) for row in rows])
        results = decode_page_lines(model, processor, np.array([1, 2]), {'max_new_tokens': 3})
        self.assertEqual(calls, [([1, 2], 3), ([2], 5)])
        self.assertEqual(results, [('10', {'max_new_tokens': 3}), ('11 12 13', {'max_new_tokens': 5})])
