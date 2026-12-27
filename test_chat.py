import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import main


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = os.environ.get('PROMETHEUS_DB')
        os.environ['PROMETHEUS_DB'] = str(Path(self.tmp.name) / 'chat_test.db')
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        if self.old_db is None:
            os.environ.pop('PROMETHEUS_DB', None)
        else:
            os.environ['PROMETHEUS_DB'] = self.old_db
        self.tmp.cleanup()

    def test_chat_slash_and_lab_thread_lifecycle(self):
        # Turn 1: slash command in auto chat mode creates a thread
        t1 = self.client.post('/api/chat', json={'message': '/logic implies(A,B)\nA\nB', 'mode': 'chat'})
        self.assertEqual(t1.status_code, 200)
        d1 = t1.json()
        tid = d1['thread']['id']
        self.assertIn('Entailed', d1['assistant_message']['content'])

        # Turn 2: run bayesian lab inside the same thread
        t2 = self.client.post(
            '/api/chat',
            json={
                'thread_id': tid,
                'message': '{"alpha":2,"beta":2,"successes":14,"trials":20}',
                'mode': 'bayesian',
            },
        )
        self.assertEqual(t2.status_code, 200)
        d2 = t2.json()
        self.assertIn('Posterior Beta(16, 8)', d2['assistant_message']['content'])
        self.assertEqual(len(d2['assistant_message']['meta']['series']), 101)

        # List threads & read full history (4 messages: 2 user, 2 assistant)
        threads = self.client.get('/api/chats').json()['threads']
        self.assertEqual(len(threads), 1)
        full = self.client.get(f'/api/chats/{tid}').json()
        self.assertEqual(len(full['messages']), 4)

        # Delete thread
        self.assertEqual(self.client.delete(f'/api/chats/{tid}').status_code, 200)
        self.assertEqual(self.client.get(f'/api/chats/{tid}').status_code, 404)


if __name__ == '__main__':
    unittest.main()
