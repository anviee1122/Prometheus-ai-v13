import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import main
from lab import run as lab_run
from upgrade import compute


class V12BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get('PROMETHEUS_DB')
        os.environ['PROMETHEUS_DB'] = str(Path(self.tmp.name) / 'test_v12.db')
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        if self.old is None:
            os.environ.pop('PROMETHEUS_DB', None)
        else:
            os.environ['PROMETHEUS_DB'] = self.old
        self.tmp.cleanup()

    def test_bayesian_lab(self):
        out, series, _ = lab_run('bayesian', '{"alpha":2,"beta":2,"successes":14,"trials":20}')
        self.assertIn('Posterior Beta(16, 8)', out)
        self.assertIn('95% credible interval', out)
        self.assertEqual(len(series), 101)

    def test_timeseries_lab(self):
        out, series, _ = lab_run('timeseries', '{"y":[10,11,10.5,12,11.8,24,12.5,13,13.2,13.5],"window":3}')
        self.assertIn('Detected anomalies (|z| > 2): [5]', out)
        self.assertEqual(len(series), 10)

    def test_eda_lab(self):
        out, series, _ = lab_run('eda', '{"x":[12,14,15,15,16,18,19,20,21,22,25,42],"bins":6}')
        self.assertIn('IQR outliers: [42.0]', out)
        self.assertEqual(len(series), 6)

    def test_symbolic_solve(self):
        out, pts = compute('symbolic_solve', 'x**2 - 4')
        self.assertIn('Indefinite integral: x**3/3 - 4*x + C', out)
        self.assertIn('Roots (expr = 0): -2, 2', out)
        self.assertTrue(len(pts) > 50)

    def test_history_pin_delete_and_duration(self):
        res = self.client.post('/api/run', json={'mode': 'symbolic_solve', 'query': 'x**2 - 1'})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn('duration_ms', body)
        self.assertEqual(body['mode'], 'symbolic_solve')

        hist = self.client.get('/api/history').json()
        self.assertEqual(len(hist), 1)
        hid = hist[0]['id']

        pin = self.client.post(f'/api/history/{hid}/pin')
        self.assertEqual(pin.status_code, 200)
        self.assertEqual(pin.json()['pinned'], 1)

        search = self.client.get('/api/search', params={'q': 'x**2'}).json()
        self.assertEqual(len(search['history']), 1)

        delete = self.client.delete(f'/api/history/{hid}')
        self.assertEqual(delete.status_code, 200)
        self.assertEqual(self.client.get('/api/history').json(), [])
        self.assertEqual(self.client.delete(f'/api/history/{hid}').status_code, 404)

    def test_projects_and_documents_and_assets(self):
        r = self.client.post('/api/run', json={'mode': 'projects', 'query': 'V12 Study'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get('/api/projects').json()['projects'], ['V12 Study'])
        self.assertEqual(self.client.delete('/api/projects/V12%20Study').status_code, 200)
        self.assertEqual(self.client.get('/api/projects').json()['projects'], [])

        self.assertEqual(self.client.get('/api/documents').json(), [])
        self.assertEqual(self.client.delete('/api/documents/missing.pdf').status_code, 404)
        self.assertEqual(
            self.client.delete('/api/history/1', headers={'Origin': 'https://evil.example'}).status_code,
            403,
        )
        logo = self.client.get('/assets/logo.png')
        self.assertEqual(logo.status_code, 200)
        fav = self.client.get('/favicon.ico')
        self.assertEqual(fav.status_code, 200)


if __name__ == '__main__':
    unittest.main()
