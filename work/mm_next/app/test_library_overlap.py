"""API tests using synthetic masks and an isolated library."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from mm_next.app import library_inventory
from mm_next.app.mask_api import MaskAPI, PREFIX


class LibraryOverlapTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library_inventory, 'LIBRARY', root))
        self.folder = root / 'cross'
        self.folder.mkdir()
        self.index = self.folder / 'index.json'
        self.api = MaskAPI(None, None, {}, None, None, None, None)
        self.url = PREFIX + '/library/overlap'
        self.identity = dict(group='sample', case='編號 1', view='left', input='sample.webp')
        self.params = {k: [v] for k, v in dict(self.identity, pack='cross').items()}
        self.entry = dict(self.identity, layer='a', current='p.png', reference='r.png',
                          currentPixels=555, currentStatus='review', referenceLabel='公開人工',
                          dice=.875)
        self.write(self.entry)
        Image.new('L', (3, 2), 128).save(self.folder / 'sample.webp')
        pred = Image.new('L', (3, 2))
        pred.putdata([1, 1, 0, 0, 1, 0])
        pred.save(self.folder / 'p.png')
        ref = Image.new('RGBA', (3, 2))
        ref.putalpha(Image.frombytes('L', (3, 2), bytes([0, 255, 0, 0, 0, 255])))
        ref.save(self.folder / 'r.png')

    def write(self, *entries):
        self.index.write_text(json.dumps({'entries': entries}), encoding='utf-8')

    def request(self, query=None):
        return self.api.request('GET', self.url, self.params if query is None else query)

    def layers(self):
        response = self.request()
        self.assertEqual(response.status, 200, response.body)
        body = json.loads(json.dumps(response.body, allow_nan=False))
        layers = body.pop('layers')
        self.assertEqual(body, dict(self.identity, pack='cross'))
        return layers

    def test_discovery_schema_and_read_only(self):
        links = self.api.request('GET', PREFIX, {}).body['links']
        self.assertEqual(links['libraryOverlap'], self.url)
        schema = json.loads(self.api.request('GET', links['openapi'], {}).body)
        spec = schema['paths']['/library/overlap']['get']
        self.assertCountEqual([p['name'] for p in spec['parameters'] if p['required']], self.params)
        before = {p: p.read_bytes() for p in self.folder.iterdir()}
        layer, = self.layers()
        self.assertCountEqual(schema['components']['schemas']['LibraryOverlapLayer']['required'], layer)
        self.assertEqual(self.api.request('POST', self.url, self.params, {}).status, 404)
        self.assertEqual({p: p.read_bytes() for p in self.folder.iterdir()}, before)

    def test_pixel_counts_use_present_pngs_not_index_metrics(self):
        layer, = self.layers()
        grid = dict(width=3, height=2)
        self.assertEqual(layer, dict(
            layer='a', currentStatus='review', referenceSource='manual', currentFile='ready',
            referenceFile='ready', currentGrid=grid, referenceGrid=grid, reportedDice=.875,
            status='compared', predictedPixels=3, referencePixels=2, common=1,
            predictedOnly=2, referenceOnly=1, iou=.25, dice=.4))

    def test_never_borrows_from_another_row(self):
        self.write(dict(self.entry, reference=None), dict(self.entry, view='other'),
                   dict(self.entry, input='other.webp'), dict(self.entry, group='other'),
                   dict(self.entry, case='other'),
                   dict(self.entry, layer='b', current=None, referenceLabel='仿真'))
        a, b = self.layers()
        self.assertEqual((a['status'], a['referenceSource']), ('noReference', 'unlisted'))
        self.assertEqual((b['status'], b['referenceSource']), ('noPrediction', 'synthetic'))
        for row in (a, b):
            self.assertIsNone(row['dice'])
            self.assertIsNone(row['common'])
            self.assertEqual(row['reportedDice'], .875)

    def test_missing_and_corrupt_files_are_not_blank_masks(self):
        (self.folder / 'bad.png').write_bytes(b'no image')
        self.write(dict(self.entry, current='missing.png', reference='bad.png', dice=True),
                   dict(self.entry, layer='b', current=None, reference=None, dice=10))
        a, b = self.layers()
        self.assertEqual((a['currentFile'], a['referenceFile']), ('missingFile', 'invalidFile'))
        self.assertEqual((b['currentFile'], b['referenceFile']), ('unlisted', 'unlisted'))
        for row in (a, b):
            self.assertEqual(row['status'], 'neither')
            for key in ('predictedPixels', 'referencePixels', 'currentGrid', 'referenceGrid',
                        'reportedDice', 'iou', 'dice'):
                self.assertIsNone(row[key])

    def test_no_resize_or_empty_pair_scores(self):
        Image.new('L', (2, 3)).save(self.folder / 'blank.png')
        self.write(dict(self.entry, reference='blank.png'), dict(self.entry, layer='b',
                   current='blank.png', reference='blank.png'))
        a, b = self.layers()
        self.assertEqual(a['status'], 'differentShape')
        self.assertEqual(a['referenceGrid'], dict(width=2, height=3))
        self.assertEqual(a['referencePixels'], 0)
        self.assertIsNone(a['common'])
        self.assertEqual((b['status'], b['common']), ('bothEmpty', 0))
        for row in (a, b):
            self.assertIsNone(row['iou'])
            self.assertIsNone(row['dice'])

    def test_exact_query_and_unique_layers(self):
        for key in self.params:
            for query in ({k: v for k, v in self.params.items() if k != key},
                          dict(self.params, **{key: ['']}),
                          dict(self.params, **{key: self.params[key] * 2})):
                with self.subTest(query=query):
                    self.assertEqual(self.request(query).status, 422)
        for change in (dict(path=['xx']), dict(pack=['../cross']), dict(input=['../image'])):
            self.assertEqual(self.request(dict(self.params, **change)).status, 422)
        self.assertEqual(self.request(dict(self.params, view=['right'])).status, 404)
        self.write(self.entry, self.entry)
        self.assertEqual(self.request().status, 422)

    def test_unsafe_asset_and_symlink_rejected(self):
        (self.folder / 'link.png').symlink_to(self.folder / 'p.png')
        for name in ('../p.png', '/p.png', '..\\p.png', 'link.png'):
            with self.subTest(name=name):
                self.write(dict(self.entry, current=name))
                self.assertEqual(self.request().status, 422)
        self.index.rename(self.folder / 'actual.json')
        self.index.symlink_to(self.folder / 'actual.json')
        self.assertEqual(self.request().status, 422)


if __name__ == '__main__':
    unittest.main()
