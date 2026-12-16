"""Synthetic regression tests for local tone and texture masks."""

from base64 import b64decode
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from mm_next.app import visible_features as features


def encode(image, fmt='PNG', **options):
    buffer = BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


class VisibleFeaturesTest(unittest.TestCase):
    def test_flat_and_nearly_flat_fields_stay_empty(self):
        for contrast in (0, 3):
            with self.subTest(contrast=contrast):
                field = np.full((96, 120), 128, dtype=np.uint8)
                field[30:42, 25:37] += contrast
                masks = features.segment(Image.fromarray(field))
                self.assertEqual(set(masks), {'dark', 'bright', 'texture'})
                for mask in masks.values():
                    self.assertEqual(mask.shape, field.shape)
                    self.assertEqual(mask.dtype, np.bool_)
                    self.assertFalse(mask.any())

    def test_both_polarities_at_different_contrasts(self):
        for contrast in (20, 100):
            with self.subTest(contrast=contrast):
                field = np.full((96, 120), 128, dtype=np.uint8)
                field[30:42, 25:37] -= contrast
                field[30:42, 72:84] += contrast
                masks = features.segment(Image.fromarray(field))
                self.assertTrue(masks['dark'][35, 31])
                self.assertTrue(masks['bright'][35, 78])
                self.assertFalse((masks['dark'] & masks['bright']).any())

    def test_isolated_highlight_has_no_dark_halo(self):
        field = Image.new('L', (120, 96), 128)
        field.paste(224, (30, 35, 65, 60))
        masks = features.segment(field)
        self.assertTrue(masks['bright'][47, 48])
        self.assertFalse(masks['dark'].any())

    def test_local_tone_survives_opposite_contrast_elsewhere(self):
        field = np.full((96, 128), 64, dtype=np.uint8)
        field[10:86, 8:13] = 42
        field[10:86, 25:30] = 42
        field[30:60, 80:110] = 240
        for image, faint, strong in ((field, 'dark', 'bright'), (255 - field, 'bright', 'dark')):
            with self.subTest(faint=faint):
                masks = features.segment(Image.fromarray(image))
                self.assertTrue(masks[strong][45, 95])
                self.assertTrue(masks[faint][48, 10])
                self.assertTrue(masks[faint][48, 27])
                self.assertFalse(masks[faint][48, 18])

    def test_neutral_padding_ignores_fringe_and_noise_but_retains_detail(self):
        field = np.full((96, 128), 128, dtype=np.uint8)
        field[10:86, 12:116] = 118  # Faint border from resampling.
        field[12:84, 14:114] = 42
        field[5, 32:96:3] = 220
        field[90, 32:96:3] = 24
        checker = (np.indices((32, 48)) // 2).sum(axis=0) % 2
        field[32:64, 40:88] = np.where(checker, 64, 20)
        padding = np.ones(field.shape, dtype=bool)
        padding[12:84, 14:114] = False
        masks = features.segment(Image.fromarray(field))
        self.assertTrue(masks['texture'][42:54, 58:70].all())
        for name, mask in masks.items():
            with self.subTest(layer=name):
                self.assertFalse(mask[padding].any())

    def test_repeated_detail_separate_from_smooth_gradient(self):
        field = np.tile(np.linspace(15, 235, 120, dtype=np.uint8), (96, 1))
        self.assertFalse(features.segment(Image.fromarray(field))['texture'].any())
        checker = (np.indices((40, 40)) // 2).sum(axis=0) % 2
        field[25:65, 35:75] = np.where(checker, 224, 32)
        texture = features.segment(Image.fromarray(field))['texture']
        self.assertTrue(texture[40:50, 50:60].all())
        self.assertFalse(texture[:, :20].any())

    def test_single_sharp_edge_has_no_texture(self):
        y, x = np.indices((128, 128))
        for edge in (x > 64, x > y, (x - 64)**2 + (y - 64)**2 < 32**2):
            field = np.where(edge, 240, 16).astype(np.uint8)
            self.assertFalse(features.segment(Image.fromarray(field))['texture'].any())

    def test_uniformly_repeating_texture(self):
        y, x = np.indices((128, 128))
        for pattern in ((x // 2) % 2, (x // 2 + y // 2) % 2):
            field = (pattern * 224 + 16).astype(np.uint8)
            self.assertTrue(features.segment(Image.fromarray(field))['texture'][8:-8, 8:-8].all())

    def test_transparent_pixels_neither_leak_nor_create_contrast(self):
        field = Image.new('RGBA', (120, 96), (0, 0, 0, 0))
        field.paste((255, 255, 255, 0), (60, 0, 120, 96))
        for alpha in (0, 255):
            with self.subTest(alpha=alpha):
                field.paste((128, 128, 128, alpha), (20, 20, 100, 76))
                for mask in features.segment(field).values():
                    self.assertFalse(mask.any())

    def test_exif_orientation_and_binary_png_round_trip(self):
        image = Image.new('L', (120, 96), 128)
        image.paste(32, (10, 24, 22, 36))
        image.paste(224, (60, 42, 72, 54))
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        output = features.analyze_bytes(encode(image, exif=exif))
        self.assertEqual((output['width'], output['height']), (96, 120))
        expected = features.segment(image.transpose(Image.Transpose.ROTATE_270))
        self.assertEqual(output['layers'].keys(), expected.keys())
        for name, layer in output['layers'].items():
            with self.subTest(name=name):
                data = b64decode(layer['pngBase64'], validate=True)
                with Image.open(BytesIO(data)) as png:
                    self.assertEqual((png.format, png.mode), ('PNG', 'L'))
                    np.testing.assert_array_equal(np.asarray(png), expected[name] * 255)
                self.assertEqual(layer['pixels'], int(expected[name].sum()))

    def test_reject_invalid_small_and_multiple_frames(self):
        page = Image.new('L', (40, 40))
        pages = encode(page, 'TIFF', save_all=True, append_images=[page])
        for data in (b'', b'not an image', encode(Image.new('L', (48, 31))), pages):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                features.decode_image(data)

    def test_reject_excessive_file_and_pixel_counts(self):
        data = encode(Image.new('L', (40, 40)))
        for limit, value in (('MAX_UPLOAD', len(data) - 1), ('IMAGE_PIXELS', 1599)):
            with self.subTest(limit=limit), patch.object(features, limit, value):
                with self.assertRaises(ValueError):
                    features.decode_image(data)


if __name__ == '__main__':
    unittest.main()
