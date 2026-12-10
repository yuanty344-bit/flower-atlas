"""检查102类标签与官方划分，防止漏类、错位和测试集泄漏。"""
import json
import unittest
from scipy.io import loadmat
from torchvision.datasets import Flowers102
from flowers import ROOT, FLOWERS, public_flowers

class DataTests(unittest.TestCase):
    def test_display_profiles_preserve_model_catalog(self):
        original = json.loads((ROOT/'flower_catalog.json').read_text(encoding='utf-8'))
        profiles = public_flowers()
        self.assertEqual(FLOWERS, original)
        self.assertEqual([f['id'] for f in profiles], list(range(1, 103)))
        self.assertEqual([f['english'] for f in profiles], [f['english'] for f in original])
        self.assertEqual(len({f['tip'] for f in profiles}), 102)
        for profile in profiles:
            with self.subTest(id=profile['id']):
                self.assertRegex(profile['name'], r'[\u4e00-\u9fff]')
                self.assertEqual(len(profile['features']), 2)
                for field in ['scientific', 'family', 'habit', 'comparison', 'sources']:
                    self.assertTrue(profile[field])
                for source in profile['sources']:
                    self.assertTrue(source['url'].startswith('https://'))
        self.assertEqual(profiles[88]['name'], '旱金莲')
        self.assertIn('name_note', profiles[88])
        profiles[0]['name'] = 'changed display copy'
        self.assertEqual(FLOWERS, original)

    def test_official_labels_splits_and_samples(self):
        self.assertEqual([f['id'] for f in FLOWERS], list(range(1,103)))
        self.assertEqual([f['english'] for f in FLOWERS], list(Flowers102.classes))
        manifest = json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['flowers'], FLOWERS)
        official = loadmat(ROOT/'data/flowers-102/setid.mat')
        labels = loadmat(ROOT/'data/flowers-102/imagelabels.mat')['labels'].ravel()
        seen = set()
        for split, key, count in [('train','trnid',1020),('val','valid',1020),('test','tstid',6149)]:
            rows = manifest['splits'][split]
            files = {row['file'] for row in rows}
            self.assertEqual(len(rows), count)
            self.assertEqual(files, {f'image_{int(i):05d}.jpg' for i in official[key].ravel()})
            self.assertFalse(seen & files)
            seen.update(files)
            self.assertEqual({row['label'] for row in rows}, set(range(102)))
            for row in rows:
                i = int(row['file'][6:11])
                self.assertEqual(int(labels[i-1]), row['oxford_id'])
                self.assertEqual(row['label']+1, row['oxford_id'])
        samples = json.loads((ROOT/'data/samples.json').read_text())
        self.assertEqual(set(samples), {str(i) for i in range(1,103)})
        for row in manifest['splits']['train']:
            if samples[str(row['oxford_id'])] == row['file']:
                self.assertTrue((ROOT/'data/flowers-102/jpg'/row['file']).is_file())
        self.assertTrue(set(samples.values()) <= {r['file'] for r in manifest['splits']['train']})

if __name__ == '__main__':
    unittest.main()
