"""验证识别接口、输入校验和已移除功能；假模型不用于准确率评估。"""
import io
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from app import create_app

class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.fake = lambda image: [dict(flower_id=54, score=.8), dict(flower_id=49, score=.15), dict(flower_id=5, score=.05)]
        self.app = create_app(predictor=self.fake)
        self.app.testing = True
        self.client = self.app.test_client()
        self.authorize()

    def authorize(self):
        self.client.get('/')
        with self.client.session_transaction() as session:
            self.headers = {'X-CSRF-Token': session['csrf']}

    def image_data(self, size=(96, 96)):
        data = io.BytesIO()
        Image.new('RGB', size, '#ffd200').save(data, 'PNG')
        data.seek(0)
        return {'image': (data, 'flower.png')}

    def test_prediction_without_persistence(self):
        data = self.image_data()
        with patch.object(Image.Image, 'save') as save, patch.object(Path, 'write_text') as write, patch.object(Path, 'mkdir') as mkdir:
            client = create_app(predictor=self.fake).test_client()
            client.get('/')
            with client.session_transaction() as session:
                headers = {'X-CSRF-Token': session['csrf']}
            result = client.post('/api/predict', data=data, headers=headers)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json, {'predictions': self.fake(None), 'remaining_predictions': []})
            save.assert_not_called()
            write.assert_not_called()
            mkdir.assert_not_called()

    def test_removed_routes_are_unavailable(self):
        for url in ['/api/observations', '/api/metrics', '/report/training.png', '/uploads/old.jpg']:
            with self.subTest(url=url):
                self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post('/api/observations', json={}).status_code, 404)

    def test_remaining_candidates_preserve_scores(self):
        predictions = [dict(flower_id=i+1, score=(102-i)/5253) for i in range(102)]
        self.client = create_app(predictor=lambda image: predictions).test_client()
        self.authorize()
        result = self.client.post('/api/predict', data=self.image_data(), headers=self.headers).json
        self.assertEqual(result['predictions'], predictions[:3])
        self.assertEqual(result['remaining_predictions'], predictions[3:])
        self.assertAlmostEqual(sum(p['score'] for p in result['predictions']+result['remaining_predictions']), 1)

    def test_flowers_and_status(self):
        status = self.client.get('/api/status').json
        flowers = self.client.get('/api/flowers').json
        self.assertTrue(status['model_ready'])
        self.assertEqual(status['classes'], 102)
        self.assertEqual([f['id'] for f in flowers], list(range(1, 103)))
        self.assertIn('102 类', self.client.get('/').get_data(as_text=True))
        self.assertIn(54, [flower['id'] for flower in flowers])
        self.assertEqual(self.client.get('/sample/999').status_code, 404)

    def test_invalid_or_missing_image(self):
        for data in [{}, {'image': (io.BytesIO(b'not an image'), 'fake.jpg')}, self.image_data((16, 16))]:
            self.assertEqual(self.client.post('/api/predict', data=data, headers=self.headers).status_code, 400)

    def test_upload_limit(self):
        data = b'x' * (8 * 1024 * 1024 + 1)
        self.assertEqual(self.client.post('/api/predict', data=data, content_type='application/octet-stream', headers=self.headers).status_code, 413)

    def test_csrf(self):
        self.assertEqual(self.client.post('/api/predict', data=self.image_data()).status_code, 403)

    def test_mismatched_model_is_explicit(self):
        def mismatch(image):
            raise ValueError('模型类别不一致')
        self.client = create_app(predictor=mismatch).test_client()
        self.authorize()
        self.assertEqual(self.client.post('/api/predict', data=self.image_data(), headers=self.headers).status_code, 503)

    def test_startup_failure_disables_status_and_prediction(self):
        with patch('app.CHECKPOINT', Path('missing-demo-model.pt')):
            client = create_app().test_client()
        status = client.get('/api/status').json
        self.assertFalse(status['model_ready'])
        self.assertIn('重新启动', status['error'])
        client.get('/')
        with client.session_transaction() as session:
            headers = {'X-CSRF-Token': session['csrf']}
        self.assertEqual(client.post('/api/predict', data=self.image_data(), headers=headers).status_code, 503)

    def test_missing_model_is_explicit(self):
        def missing(image):
            raise FileNotFoundError('Model not trained')
        self.client = create_app(predictor=missing).test_client()
        self.authorize()
        self.assertEqual(self.client.post('/api/predict', data=self.image_data(), headers=self.headers).status_code, 503)

if __name__ == '__main__':
    unittest.main()
