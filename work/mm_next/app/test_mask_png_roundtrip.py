"""Check binary mask storage and COCO export with synthetic PNGs only."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from mm_next.app import test_results as results
from mm_next.app.mask_store import CATEGORIES, DATASET_ROOT, LOCAL_SPLIT, binary_image, mask_path, png


class MaskPngRoundTripTest(unittest.TestCase):
    size = (11, 7)

    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(results, 'infer_direction', return_value=None))
        colors = {key: (120, 180, 200) for key in results.LAYERS}
        display = png(Image.new('RGB', self.size))
        # Different rectangles catch swapped layers and incorrect RLE ordering.
        fixtures = [
            ('L', 1, (0, 0, 2, 3)),
            ('L', 255, (5, 1, 8, 4)),
            ('RGBA', (0, 0, 0, 255), (4, 2, 5, 6)),
            ('1', 255, (7, 5, 11, 7)),
            ('L', 0, None),
        ]
        self.expected = {}
        buffer = BytesIO()
        with ZipFile(buffer, 'w') as archive:
            archive.writestr(results.DISPLAY, display)
            for key, (mode, fill, box) in zip(results.LAYERS, fixtures, strict=True):
                mask = Image.new(mode, self.size)
                expected = Image.new('L', self.size)
                if box:
                    mask.paste(fill, box)
                    expected.paste(255, box)
                archive.writestr(f'gray/{key}.png', png(mask))
                self.expected[key] = expected

        draft = results.TestDraft(buffer.getvalue(), 'gray', (('page.png', display),),
                                  'fixture', 'unknown', 'test')
        self.archive = buffer.getvalue()
        results.TestResultStore(root, colors).save('page', draft)
        self.store = results.TestResultStore(root, colors)

    def assert_mask(self, data, expected):
        with Image.open(BytesIO(data)) as saved:
            self.assertEqual(saved.size, self.size)
            self.assertEqual(saved.convert('L').tobytes(), expected.tobytes())

    def test_reopen_preserves_all_layers_including_empty(self):
        _, predicted, edited, _ = self.store.snapshot('page', results.LAYERS)
        self.assertEqual(predicted.keys(), self.expected.keys())
        self.assertFalse(edited)
        for key, expected in self.expected.items():
            with self.subTest(layer=key):
                self.assert_mask(predicted[key], expected)

    def test_packaged_result_keeps_preexisting_png_layers(self):
        from mm_next.app import serve

        root = Path(self.enterContext(TemporaryDirectory()))
        replay = root / 'replay'
        replay.mkdir()
        (root / 'gray').mkdir()
        display = root / 'display.png'
        with ZipFile(BytesIO(self.archive)) as archive:
            display.write_bytes(archive.read(results.DISPLAY))
            for key in self.expected:
                name = f'gray/{key}.png'
                (root / name).write_bytes(archive.read(name))
        manifest = dict(width=self.size[0], height=self.size[1], display=str(display),
                        gray_png=str(display), layerScopes=dict.fromkeys(self.expected, 'fixture'),
                        mode='assignment_gray', routeLabel='fixture')
        rows = [dict(layer=k, method='gray', predicted=True, status='fixture', agreement=None)
                for k in self.expected]
        (replay / 'manifest.json').write_text(json.dumps([manifest]))
        (replay / 'evaluation.json').write_text(json.dumps(dict(records=rows)))
        (root / 'diagnostics.json').write_text('{}')
        with patch.object(serve, 'infer_direction', return_value=None):
            packet, data = serve.collect(root)
        with ZipFile(BytesIO(data)) as archive:
            for key, expected in self.expected.items():
                with self.subTest(layer=key):
                    self.assertEqual(packet['layers'][key]['gray']['pixels'], expected.histogram()[255])
                    self.assert_mask(archive.read(f'gray/{key}.png'), expected)

    def test_edit_and_download_do_not_drop_unmodified_masks(self):
        key = results.LAYERS[0]
        mask = Image.new('LA', self.size, (255, 0))
        mask.paste((0, 255), (3, 1, 7, 4))
        record = self.store.update_edited('page', {key: png(mask)}, 0)
        edited = self.expected.copy()
        edited[key] = mask.getchannel('A')
        with ZipFile(BytesIO(self.store.download('page'))) as archive:
            for layer, expected in edited.items():
                self.assert_mask(archive.read('page/' + record['masks'][layer]), expected)
                self.assert_mask(archive.read('page/' + record['predicted'][layer]), self.expected[layer])

    def test_coco_png_and_rle_match_source_pixels(self):
        dataset = DATASET_ROOT / LOCAL_SPLIT
        data = self.store.export('page', 'predicted', LOCAL_SPLIT)
        with ZipFile(BytesIO(data)) as archive:
            manifest = json.loads(archive.read(str(dataset / '_annotations.coco.json')))
            annotations = {a['category_id']: a for a in manifest['annotations']}
            self.assertEqual(len(annotations), len(manifest['annotations']))
            for key, expected in self.expected.items():
                with self.subTest(layer=key):
                    self.assert_mask(archive.read(str(dataset / mask_path(key))), expected)
                    category = CATEGORIES[key][0]
                    if expected.getbbox() is None:
                        self.assertNotIn(category, annotations)
                        continue
                    annotation = annotations[category]
                    self.assertEqual(annotation['area'], expected.histogram()[255])
                    rle = annotation['segmentation']
                    self.assertEqual(rle['size'], [expected.height, expected.width])
                    counts = rle['counts']
                    decoded = np.repeat(np.arange(len(counts)) % 2, counts)
                    np.testing.assert_array_equal(decoded.reshape(rle['size'], order='F'),
                                                  np.asarray(expected) != 0)


class MaskEncodingTest(unittest.TestCase):
    def test_threshold_and_transparency(self):
        cases = [
            ('L', [0, 0, 0, 0], [0, 0, 0, 0]),
            ('L', [0, 1, 127, 128], [0, 0, 0, 255]),
            ('LA', [(255, 0), (0, 255), (0, 0), (0, 1)], [0, 255, 0, 255]),
            ('LA', [(0, 255)] * 4, [0, 0, 0, 0]),
            ('RGBA', [(255, 255, 255, 0), (0, 0, 0, 255), (1, 1, 1, 255), (0, 0, 0, 0)],
             [0, 0, 255, 0]),
            ('RGB', [(0, 0, 255), (0, 0, 0), (127, 0, 0), (0, 128, 0)], [255, 0, 0, 255]),
        ]
        for mode, samples, expected in cases:
            with self.subTest(mode=mode, samples=samples):
                image = Image.new(mode, (4, 1))
                image.putdata(samples)
                plane = binary_image(png(image), image.size)
                self.assertEqual(plane.tobytes(), bytes(expected))
                self.assertEqual(binary_image(png(plane), image.size).tobytes(), plane.tobytes())

    def test_edit_api_still_requires_black_and_white(self):
        from base64 import b64encode
        from mm_next.app.mask_operations import _read_edit_png

        mask = Image.new('L', (2, 2), 1)
        with self.assertRaises(ValueError):
            _read_edit_png(b64encode(png(mask)).decode(), mask.size)
