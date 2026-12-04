import json
from pathlib import Path
import tempfile
import unittest

from viewer import Experiment


class ReaderTests(unittest.TestCase):
    def fixture(self, path):
        (path/'args.json').write_text(json.dumps({'rounds': 2}))
        (path/'pool_0.json').write_text('{"exprs": ["$close"]}')
        (path/'pool_0.metrics.json').write_text('{"Test": {"ric": 0.1}}')
        return Experiment(path)

    def test_partial_line_is_preserved_and_reload_detects_append(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); reader=self.fixture(p)
            f=p/'round_1.jsonl'
            f.write_text('{"event":"llm_request","attempt":1}\n{"event":')
            r=reader.round(1)
            self.assertEqual(r['records'][0]['line'],1)
            self.assertEqual(r['warnings'][0]['line'],2)
            self.assertEqual(r['warnings'][0]['raw'],'{"event":')
            f.write_text('{"event":"update","offspring":1,"added":["$open"]}\n')
            self.assertEqual(reader.round(1)['warnings'],[])
            self.assertEqual(reader.meta()['complete'],0)
            (p/'pool_1.json').write_text('{"exprs":["$open"]}')
            self.assertEqual(reader.meta()['complete'],1)
            self.assertFalse(reader.meta()['rounds'][1]['evaluated'])
            (p/'pool_1.metrics.json').write_text('{"Test":{"ric":0.2}}')
            self.assertEqual(reader.meta()['complete'],1)

    def test_file_access_is_manifest_scoped(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); reader=self.fixture(p)
            (p/'.env').write_text('SECRET=test')
            for name in ('../args.json','/etc/passwd','.env'):
                with self.assertRaises(FileNotFoundError): reader.file(name)
            (p/'external.json').symlink_to('/etc/passwd')
            with self.assertRaises(FileNotFoundError): reader.file('external.json')

    def test_empty_round_and_unknown_events_are_visible(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); reader=self.fixture(p)
            (p/'round_2.jsonl').write_text('{"event":"future_event","value":"<script>"}\n')
            self.assertEqual(reader.rounds(),[0,2])
            self.assertEqual(reader.round(2)['records'][0]['value']['value'],'<script>')
            self.assertEqual(reader.meta()['rounds'][1]['counts']['future_event'],1)


if __name__=='__main__': unittest.main()
