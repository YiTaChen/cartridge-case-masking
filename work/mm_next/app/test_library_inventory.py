"""Run from the project root with PYTHONPATH=work python -m unittest mm_next.app.test_library_inventory."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mm_next.app import library_inventory
from mm_next.app.mask_api import MaskAPI, PREFIX


def entry(layer, **fields):
    return dict(group='demo', case='sample', view='top', layer=layer, input='page.png') | fields


class InventoryTest(unittest.TestCase):
    def test_current_counts_and_statuses_are_independent(self):
        rows = [
            entry('a', current='a.png', currentPixels=0, currentStatus='review'),
            entry('b', current='b.png', currentPixels=12),
            entry('c', current='absent.png', currentPixels=0),
            entry('d', current=None, currentPixels=0, currentLabel='未評估'),
            entry('e', current='e.png'),
        ]
        files = {'page.png', 'a.png', 'b.png', 'e.png'}
        view, = library_inventory.summarize('gray', rows, files)
        self.assertEqual(view['layers'], 5)
        self.assertFalse(view['inputMissing'])
        self.assertEqual(view['current'], {'empty': 1, 'nonempty': 1, 'missingFile': 1,
                                           'unlisted': 1, 'unknownPixels': 1})
        self.assertEqual(view['statuses'], {'review': 1, 'unassessed': 1, 'unspecified': 3})
        self.assertEqual(view['declaredEmptyReferences'], 0)

    def test_invalid_counts_do_not_imply_empty_or_nonempty(self):
        for pixels in (None, -1, False, True, 0.5, '0'):
            with self.subTest(pixels=pixels):
                row = entry('a', current='a.png', currentPixels=pixels)
                self.assertEqual(library_inventory.current_state(row, {'a.png'}), 'unknownPixels')

    def test_legacy_labels_only_supply_missing_statuses(self):
        row = entry('a', currentLabel='待複核 · 空遮罩', current='a.png', currentPixels=0)
        self.assertEqual(library_inventory.status(row), 'review')
        row.update(currentStatus='unassessed')
        self.assertEqual(library_inventory.status(row), 'unassessed')

    def test_reference_origin_is_separate_from_file_availability(self):
        rows = [
            entry('a', reference='a.png', referenceLabel='公開人工標註，已確認此層為空'),
            entry('b', reference='b.png', referenceLabel='2D 人工標註重投影'),
            entry('c', reference='c.png', referenceLabel='仿真產生'),
            entry('d', reference='d.png', referenceLabel='AI agent 修訂'),
            entry('e', reference='missing.png', referenceLabel='未分類'),
            entry('f', reference=None, referenceLabel='公開人工標註，已確認此層為空'),
        ]
        view, = library_inventory.summarize('cross', rows, {'a.png', 'b.png', 'c.png', 'd.png'})
        self.assertTrue(view['inputMissing'])
        self.assertEqual(view['references'], {'manual': 1, 'projected': 1, 'synthetic': 1,
                                             'agent': 1, 'other': 1, 'unlisted': 1})
        self.assertEqual(view['missingReferences'], 1)
        self.assertEqual(view['declaredEmptyReferences'], 1)

    def test_duplicate_or_malformed_rows_are_rejected(self):
        for rows in ([entry('a'), entry('a')], [entry('')], [entry('a', input=None)],
                     [entry('a', referenceLabel=42)], [None]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(library_inventory.summarize('gray', rows, set()))

    def test_only_explicit_reference_flags_count(self):
        rows = [
            entry('a', reference='a.png', referenceLabel='公開人工 · 疑似誤標'),
            entry('b', reference='b.png', referenceLabel='公開人工 · 待複核'),
            entry('c', currentStatus='review'),
        ]
        view, = library_inventory.summarize('gray', rows, {'a.png', 'b.png'})
        self.assertEqual((view['flaggedReferences'], view['pendingReferences']), (1, 1))
        self.assertEqual(view['declaredEmptyReferences'], 0)


class InventoryAPITest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(library_inventory, 'LIBRARY', root))
        for name in ('gray', 'cross'):
            folder = root / name
            folder.mkdir()
            rows = [entry('a'), entry('a', input='other.png')]
            (folder / 'index.json').write_text(json.dumps({'entries': rows}), encoding='utf-8')
            (folder / 'page.png').touch()
        self.api = MaskAPI(None, None, {}, None, None, None, None)
        self.url = PREFIX + '/library/inventory'

    def test_discovery_and_distinct_inputs_and_packs(self):
        links = self.api.request('GET', PREFIX, {}).body['links']
        self.assertEqual(links['libraryInventory'], self.url)
        response = self.api.request('GET', links['libraryInventory'], {})
        self.assertEqual(response.status, 200)
        views = json.loads(json.dumps(response.body))['views']
        self.assertCountEqual([(v['pack'], v['input'], v['inputMissing']) for v in views],
                              [(p, f, f == 'other.png') for p in ('gray', 'cross')
                               for f in ('page.png', 'other.png')])
        selected = self.api.request('GET', self.url, {'pack': ['cross']})
        self.assertEqual(selected.body['views'], [v for v in views if v['pack'] == 'cross'])

    def test_rejects_paths_and_ambiguous_parameters(self):
        for query in ({'pack': ['../gray']}, {'pack': ['/tmp']}, {'path': ['gray']},
                      {'pack': ['gray', 'cross']}):
            with self.subTest(query=query):
                response = self.api.request('GET', self.url, query)
                self.assertEqual(response.status, 422)
                self.assertEqual(response.body['error'], 'invalid_request')

    def test_read_only(self):
        self.assertEqual(self.api.request('POST', self.url, {}, {}).status, 404)
