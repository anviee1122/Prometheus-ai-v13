"""Comprehensive V13 tests for smart parsing, plain-English summaries, and all local modules."""

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import main
from discovery import equation, optimize
from lab import EXAMPLES, run as lab_run
from upgrade import compute


class V13AllModulesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.environ.get('PROMETHEUS_DB')
        os.environ['PROMETHEUS_DB'] = str(Path(self.tmp.name) / 'test_v13.db')
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        if self.old is None:
            os.environ.pop('PROMETHEUS_DB', None)
        else:
            os.environ['PROMETHEUS_DB'] = self.old
        self.tmp.cleanup()

    def test_all_lab_examples_have_summary_and_visual_data(self):
        for mode, (_, _, query) in EXAMPLES.items():
            with self.subTest(mode=mode):
                out, series, graph = lab_run(mode, query)
                self.assertIn('Summary:', out)
                if mode == 'network':
                    self.assertTrue(len(graph) > 0)
                else:
                    self.assertTrue(len(series) > 0, f'{mode} should return series data for plotting')

    def test_smart_friendly_inputs(self):
        out1, s1, _ = lab_run('bayesian', '8 out of 10')
        self.assertIn('Summary:', out1)
        self.assertEqual(len(s1), 101)

        out2, s2, _ = lab_run('montecarlo', 'mean=0 sd=1 threshold=0')
        self.assertIn('Summary:', out2)
        self.assertTrue(len(s2) > 20)

        out3, s3, _ = lab_run('ode', 'damping=0.5 frequency=2 time=10')
        self.assertIn('Summary:', out3)
        self.assertTrue(len(s3) > 50)

        out4, _, g4 = lab_run('network', 'Sunlight -> Solar Panels -> Electricity -> Battery')
        self.assertIn('DAG: True', out4)
        self.assertEqual(len(g4), 3)

        out5, s5, _ = lab_run('statistics', 'a=1,2,3,4,5 b=10,11,12,13,14')
        self.assertIn('statistically significant', out5)
        self.assertEqual(len(s5), 2)

        out6, s6 = optimize('target=0.5 time=1')
        self.assertIn('Summary:', out6)
        self.assertTrue(len(s6) > 10)

        out7, s7 = equation('x=[0,1,2,3,4,5,6,7,8,9,10,11] y=[0,1,4,9,16,25,36,49,64,81,100,121]')
        self.assertIn('Selected degree: 2', out7)
        self.assertTrue(len(s7) > 50)

        out8, s8 = compute('ml', 'x=[1,2,3,4,5,6,7,8,9,10] y=[2,4,6,8,10,12,14,16,18,20]')
        self.assertIn('Summary:', out8)
        self.assertTrue(len(s8) > 0)

    def test_logic_arrow_shorthand_and_v13_status(self):
        r = self.client.post('/api/run', json={'mode': 'logic', 'query': 'P -> Q\nP\nQ'})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()['answer'].startswith('Entailed'))
        self.assertEqual(r.json()['verification_meter']['tone'], 'proved')
        self.assertEqual(r.json()['verification_meter']['score'], 100)

        r_bad = self.client.post('/api/run', json={'mode': 'logic', 'query': 'P -> Q\nQ\nP'})
        self.assertEqual(r_bad.status_code, 200)
        self.assertEqual(r_bad.json()['verification_meter']['tone'], 'contradicted')

        b = self.client.post('/api/run', json={'mode': 'benchmark', 'query': 'run'})
        self.assertEqual(b.status_code, 200)
        self.assertIn('3/3 passed', b.json()['answer'])
        self.assertIn('| Case | Result |', b.json()['answer'])

        st = self.client.get('/api/status').json()
        self.assertEqual(st['version'], 'V13.0')

        page = self.client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('chatVoiceBtn', page.text)
        self.assertIn('wbVoiceBtn', page.text)
        self.assertIn('SpeechRecognition', page.text)

    def test_quick_email_otp_signin_and_session(self):
        saved_env = {k: os.environ.pop(k, None) for k in ('SMTP_HOST', 'SMTP_USER', 'SMTP_PASS')}
        try:
            q = self.client.post('/api/auth/quick-otp', json={'email': 'quick_researcher@example.com', 'name': 'Quick User'})
            self.assertEqual(q.status_code, 200)
            body = q.json()
            self.assertTrue(body['requires_otp'])
            code = body['email_otp']['dev_otp']

            v = self.client.post('/api/auth/login-verify', json={'challenge': body['challenge'], 'code': code})
            self.assertEqual(v.status_code, 200)
            self.assertTrue(v.json()['user']['email_verified'])

            st = self.client.get('/api/status').json()
            self.assertEqual(st['user']['email'], 'quick_researcher@example.com')
        finally:
            for k, val in saved_env.items():
                if val is not None:
                    os.environ[k] = val

    def test_quick_mobile_sms_otp_signin_and_twilio(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        saved_env = {
            k: os.environ.pop(k, None)
            for k in (
                'SMTP_HOST',
                'SMTP_USER',
                'SMTP_PASS',
                'TWILIO_ACCOUNT_SID',
                'TWILIO_AUTH_TOKEN',
                'TWILIO_FROM_NUMBER',
                'TWILIO_VERIFY_SERVICE_SID',
            )
        }
        try:
            q = self.client.post('/api/auth/quick-otp', json={'identifier': '+919876543210', 'name': 'Mobile User'})
            self.assertEqual(q.status_code, 200)
            body = q.json()
            self.assertEqual(body['channel'], 'sms')
            self.assertEqual(body['target'], '+919876543210')
            code = body['otp']['dev_otp']

            v = self.client.post('/api/auth/login-verify', json={'challenge': body['challenge'], 'code': code})
            self.assertEqual(v.status_code, 200)
            self.assertTrue(v.json()['user']['phone_verified'])
            self.assertEqual(v.json()['user']['phone'], '+919876543210')

            # Verify real Twilio SMS path when credentials are configured
            os.environ['TWILIO_ACCOUNT_SID'] = 'ACtest123'
            os.environ['TWILIO_AUTH_TOKEN'] = 'tokentest123'
            os.environ['TWILIO_FROM_NUMBER'] = '+15005550006'
            fake_resp = MagicMock()
            fake_resp.raise_for_status = MagicMock()
            fake_client = MagicMock()
            fake_client.__aenter__ = AsyncMock(return_value=fake_client)
            fake_client.__aexit__ = AsyncMock(return_value=False)
            fake_client.post = AsyncMock(return_value=fake_resp)
            with patch('auth.httpx.AsyncClient', return_value=fake_client):
                q2 = self.client.post('/api/auth/quick-otp', json={'identifier': '+919876543210'})
            self.assertEqual(q2.status_code, 200)
            self.assertEqual(q2.json()['otp']['delivery'], 'twilio')
            self.assertNotIn('dev_otp', q2.json()['otp'])
            fake_client.post.assert_awaited_once()

            # Verify Twilio Verify Service path (for trial accounts avoiding error 572006)
            os.environ['TWILIO_VERIFY_SERVICE_SID'] = 'VAtestverify123'
            fake_v_resp = MagicMock()
            fake_v_resp.raise_for_status = MagicMock()
            fake_v_resp.json = MagicMock(return_value={'status': 'approved'})
            fake_client.post = AsyncMock(return_value=fake_resp)
            with patch('auth.httpx.AsyncClient', return_value=fake_client):
                q3 = self.client.post('/api/auth/quick-otp', json={'identifier': '+919876543210'})
            self.assertEqual(q3.status_code, 200)
            self.assertEqual(q3.json()['otp']['delivery'], 'twilio_verify')
            with patch('auth.httpx.post', return_value=fake_v_resp) as mock_check:
                v3 = self.client.post('/api/auth/login-verify', json={'challenge': q3.json()['challenge'], 'code': '654321'})
            self.assertEqual(v3.status_code, 200)
            mock_check.assert_called_once()
        finally:
            os.environ.pop('TWILIO_VERIFY_SERVICE_SID', None)
            for k, val in saved_env.items():
                if val is not None:
                    os.environ[k] = val

    def test_unverified_reregister_allowed_verified_blocked(self):
        saved_env = {
            k: os.environ.pop(k, None)
            for k in (
                'SMTP_HOST',
                'SMTP_USER',
                'SMTP_PASS',
                'TWILIO_ACCOUNT_SID',
                'TWILIO_AUTH_TOKEN',
                'TWILIO_FROM_NUMBER',
                'TWILIO_VERIFY_SERVICE_SID',
            )
        }
        try:
            r1 = self.client.post(
                '/api/auth/register',
                json={'name': 'Retry User', 'email': 'retry@example.com', 'phone': '+919876543219', 'password': 'Password123!'},
            )
            self.assertEqual(r1.status_code, 200)
            # Re-registering before OTP verification succeeds without 409
            r2 = self.client.post(
                '/api/auth/register',
                json={'name': 'Retry User 2', 'email': 'retry@example.com', 'phone': '+919876543219', 'password': 'Password123!'},
            )
            self.assertEqual(r2.status_code, 200)
            code = r2.json()['email_otp']['dev_otp']
            ve = self.client.post('/api/auth/verify-email', json={'email': 'retry@example.com', 'code': code})
            self.assertEqual(ve.status_code, 200)
            # Once verified, duplicate registration returns 409
            r3 = self.client.post(
                '/api/auth/register',
                json={'name': 'Retry User 3', 'email': 'retry@example.com', 'phone': '+919876543219', 'password': 'Password123!'},
            )
            self.assertEqual(r3.status_code, 409)
        finally:
            for k, val in saved_env.items():
                if val is not None:
                    os.environ[k] = val

    def test_export_full_research_pdf_with_chart_and_citations(self):
        import base64
        import io
        from PIL import Image
        from pypdf import PdfReader

        img_buf = io.BytesIO()
        Image.new('RGB', (40, 20), color=(226, 161, 77)).save(img_buf, format='PNG')
        chart_url = 'data:image/png;base64,' + base64.b64encode(img_buf.getvalue()).decode('ascii')

        resp = self.client.post(
            '/api/export/pdf',
            json={
                'mode': 'logic',
                'query': 'P → Q\nP ⊢ Q',
                'answer': '## Formal Result\n**Z3 proved** `P → Q` ✦\n\n| Case | Result |\n|---|---|\n| 1 | PASS |',
                'duration_ms': 18,
                'verification_meter': {
                    'label': 'Z3 Formally Proved',
                    'tone': 'proved',
                    'score': 100,
                    'engine': 'Z3 SMT Solver',
                    'risk': 'None (Proved)',
                    'summary': 'Conclusion formally entailed by Z3.',
                },
                'steps': [{'mode': 'logic', 'status': 'completed'}],
                'papers': [{'title': 'Formal Logic Paper', 'year': 2025, 'url': 'https://example.org', 'excerpt': 'Verified excerpt.'}],
                'chart_png': chart_url,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers['content-type'], 'application/pdf')
        self.assertTrue(resp.content.startswith(b'%PDF-'))
        reader = PdfReader(io.BytesIO(resp.content))
        self.assertGreaterEqual(len(reader.pages), 1)
        extracted = '\n'.join(p.extract_text() or '' for p in reader.pages)
        self.assertIn('PROMETHEUS AI V13', extracted)
        self.assertIn('Z3 Formally Proved', extracted)
        self.assertIn('Formal Logic Paper', extracted)

    def test_no_code_safety_rule_builder_z3(self):
        # 1. Overlapping rules with contradictory actions
        c_resp = self.client.post(
            '/api/rules/check',
            json={
                'rules': [
                    {'name': 'Heat', 'c1_var': 'Temp', 'c1_op': '>', 'c1_val': '40', 'action_var': 'Cooling_On', 'action_val': 'true'},
                    {'name': 'Eco', 'c1_var': 'Eco_Mode', 'c1_op': '==', 'c1_val': 'true', 'action_var': 'Cooling_On', 'action_val': 'false'},
                ],
                'test_inputs': {'Temp': '45', 'Eco_Mode': 'true'},
            },
        )
        self.assertEqual(c_resp.status_code, 200)
        cd = c_resp.json()
        self.assertFalse(cd['consistent'])
        self.assertEqual(len(cd['conflicts']), 1)
        self.assertEqual(cd['verification_meter']['tone'], 'contradicted')
        self.assertEqual(len(cd['triggered']), 2)
        self.assertEqual(len(cd['scenario_conflicts']), 1)

        # 2. Consistent rules
        s_resp = self.client.post(
            '/api/rules/check',
            json={
                'rules': [
                    {'name': 'Fan', 'c1_var': 'Temp', 'c1_op': '>', 'c1_val': '35', 'action_var': 'Fan_Alert', 'action_val': 'true'},
                    {'name': 'Bat', 'c1_var': 'Battery', 'c1_op': '<', 'c1_val': '20', 'action_var': 'Low_Power', 'action_val': 'true'},
                ],
            },
        )
        self.assertEqual(s_resp.status_code, 200)
        self.assertTrue(s_resp.json()['consistent'])
        self.assertEqual(s_resp.json()['verification_meter']['tone'], 'proved')

        # 3. Unreachable dead rule
        d_resp = self.client.post(
            '/api/rules/check',
            json={
                'rules': [
                    {'name': 'Dead', 'c1_var': 'Voltage', 'c1_op': '>', 'c1_val': '12', 'c2_var': 'Voltage', 'c2_op': '<', 'c2_val': '5', 'action_var': 'Trip', 'action_val': 'true'},
                ],
            },
        )
        self.assertEqual(d_resp.status_code, 200)
        self.assertFalse(d_resp.json()['consistent'])
        self.assertEqual(len(d_resp.json()['unreachable']), 1)
        self.assertEqual(d_resp.json()['verification_meter']['tone'], 'caution')

        # 4. Inconsistent type rejected cleanly with 400
        bad = self.client.post(
            '/api/rules/check',
            json={'rules': [{'c1_var': 'X', 'c1_op': '>', 'c1_val': '10', 'action_var': 'X', 'action_val': 'true'}]},
        )
        self.assertEqual(bad.status_code, 400)

        page = self.client.get('/')
        self.assertIn('tab-rules', page.text)

    def test_plain_english_argument_critic_z3(self):
        old_key = os.environ.pop('GROQ_API_KEY', None)
        try:
            # 1. Fallacy in plain English -> Z3 catches counterexample
            r_bad = self.client.post(
                '/api/run',
                json={
                    'mode': 'critic',
                    'query': 'If it rains, the ground is wet.\nThe ground is wet.\nTherefore, it rains.',
                },
            )
            self.assertEqual(r_bad.status_code, 200)
            bd = r_bad.json()
            self.assertEqual(bd['verification_meter']['tone'], 'contradicted')
            self.assertIn('Counterexample', bd['answer'])
            self.assertTrue(len(bd['graph']) >= 1)

            # 2. Valid chain deduction -> Z3 formally proves
            r_ok = self.client.post(
                '/api/run',
                json={
                    'mode': 'critic',
                    'query': 'If battery overheating occurs, thermal cutoff triggers.\nIf thermal cutoff triggers, charging stops.\nBattery overheating occurs.\nTherefore, charging stops.',
                },
            )
            self.assertEqual(r_ok.status_code, 200)
            okd = r_ok.json()
            self.assertEqual(okd['verification_meter']['tone'], 'proved')
            self.assertIn('Entailed', okd['answer'])

            # 3. Unified slash route /critic works seamlessly
            ru = self.client.post(
                '/api/run',
                json={'mode': 'unified', 'query': '/critic If A happens, B happens.\nA happens.\nTherefore, B happens.'},
            )
            self.assertEqual(ru.status_code, 200)
            self.assertIn('Entailed', ru.json()['answer'])
        finally:
            if old_key is not None:
                os.environ['GROQ_API_KEY'] = old_key

    def test_edgehunter_arena_and_whatif_playground(self):
        from unittest.mock import AsyncMock, patch

        # 1. Edge-Case Hunter on singular + domain-restricted formula
        eh_bad = self.client.post('/api/run', json={'mode': 'edgehunter', 'query': '1 / (x - 2) + sqrt(x - 1)'})
        self.assertEqual(eh_bad.status_code, 200)
        ebd = eh_bad.json()
        self.assertEqual(ebd['verification_meter']['tone'], 'contradicted')
        self.assertIn('Division by zero', ebd['answer'])
        self.assertTrue(len(ebd['series']) > 10)

        # 2. Edge-Case Hunter on safe polynomial
        eh_ok = self.client.post('/api/run', json={'mode': 'edgehunter', 'query': 'x**2 + 1'})
        self.assertEqual(eh_ok.status_code, 200)
        self.assertEqual(eh_ok.json()['verification_meter']['tone'], 'proved')

        # 3. Edge-Case Hunter on UNSAT Z3 constraints
        eh_unsat = self.client.post('/api/run', json={'mode': 'edgehunter', 'query': 'x > 10, x < 4'})
        self.assertEqual(eh_unsat.status_code, 200)
        self.assertIn('UNSAT', eh_unsat.json()['answer'])
        self.assertEqual(eh_unsat.json()['verification_meter']['tone'], 'contradicted')

        # 4. Multi-Agent Peer Review Arena
        old_key = os.environ.pop('GROQ_API_KEY', None)
        try:
            mock_papers = AsyncMock(return_value=[{'title': 'Fast Trial 2025', 'year': 2025, 'url': 'https://example.org/1', 'excerpt': 'Observed insulin sensitivity improvement.'}])
            with patch('main.papers', mock_papers):
                ar = self.client.post('/api/run', json={'mode': 'arena', 'query': 'Does fasting improve metabolism?'})
            self.assertEqual(ar.status_code, 200)
            ad = ar.json()
            self.assertIn('Proponent Scientist', ad['answer'])
            self.assertIn('Skeptic Challenger', ad['answer'])
            self.assertIn('Referee & Citation Auditor', ad['answer'])
            self.assertEqual([s['mode'] for s in ad['steps']], ['proponent', 'skeptic', 'auditor'])
        finally:
            if old_key is not None:
                os.environ['GROQ_API_KEY'] = old_key

        # 5. Live What-If Playground rendered in HTML
        page = self.client.get('/')
        self.assertIn('renderWhatIfPlayground', page.text)
        self.assertIn('wbPlayground', page.text)

    def test_render_host_and_same_origin_security(self):
        ok_resp = self.client.post(
            '/api/run',
            headers={'Host': 'prometheus-ai-v13.onrender.com', 'Origin': 'https://prometheus-ai-v13.onrender.com'},
            json={'mode': 'logic', 'query': 'P -> Q\nP\nQ'},
        )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertTrue(ok_resp.json()['answer'].startswith('Entailed'))

        bad_resp = self.client.post(
            '/api/run',
            headers={'Host': 'prometheus-ai-v13.onrender.com', 'Origin': 'https://evil.example'},
            json={'mode': 'logic', 'query': 'P -> Q\nP\nQ'},
        )
        self.assertEqual(bad_resp.status_code, 403)

    def test_render_cloud_mongo_fallback_ignores_local_uri(self):
        from mongo_store import _use_mock, get_mongo_db

        saved = {k: os.environ.pop(k, None) for k in ('PROMETHEUS_DB', 'PROMETHEUS_MONGO_MOCK', 'MONGODB_URI', 'RENDER_SERVICE_ID')}
        try:
            os.environ['RENDER_SERVICE_ID'] = 'srv-test-render'
            os.environ['MONGODB_URI'] = 'mongodb://127.0.0.1:27017'
            is_mock, _ = _use_mock()
            self.assertTrue(is_mock)
            db = get_mongo_db()
            self.assertEqual(db.name, os.getenv('MONGODB_DB', 'prometheus_v13'))
        finally:
            for k in ('PROMETHEUS_DB', 'PROMETHEUS_MONGO_MOCK', 'MONGODB_URI', 'RENDER_SERVICE_ID'):
                os.environ.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_https_email_otp_brevo_and_resend(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        saved = {
            k: os.environ.pop(k, None)
            for k in ('BREVO_API_KEY', 'RESEND_API_KEY', 'EMAIL_FROM', 'SMTP_HOST', 'SMTP_USER', 'SMTP_PASS', 'SMTP_FROM')
        }
        try:
            fake_resp = MagicMock()
            fake_resp.raise_for_status = MagicMock()
            fake_client = MagicMock()
            fake_client.__aenter__ = AsyncMock(return_value=fake_client)
            fake_client.__aexit__ = AsyncMock(return_value=False)
            fake_client.post = AsyncMock(return_value=fake_resp)

            os.environ['BREVO_API_KEY'] = 'xkeysib-test'
            os.environ['EMAIL_FROM'] = 'sender@gmail.com'
            with patch('auth.httpx.AsyncClient', return_value=fake_client):
                r1 = self.client.post('/api/auth/quick-otp', json={'identifier': 'student@example.com'})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()['email_otp']['delivery'], 'brevo')
            self.assertNotIn('dev_otp', r1.json()['email_otp'])

            os.environ.pop('BREVO_API_KEY', None)
            os.environ['RESEND_API_KEY'] = 're_test_123'
            with patch('auth.httpx.AsyncClient', return_value=fake_client):
                r2 = self.client.post('/api/auth/quick-otp', json={'identifier': 'student2@example.com'})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()['email_otp']['delivery'], 'resend')

            # Unprefixed 10-digit Indian phone normalizes automatically to +91... for Twilio E.164
            from auth import normalize_phone

            self.assertEqual(normalize_phone('6360924486'), '+916360924486')
            self.assertEqual(normalize_phone('06360924486'), '+916360924486')
            self.assertEqual(normalize_phone('+14155550101'), '+14155550101')
        finally:
            for k in ('BREVO_API_KEY', 'RESEND_API_KEY', 'EMAIL_FROM', 'SMTP_HOST', 'SMTP_USER', 'SMTP_PASS', 'SMTP_FROM'):
                os.environ.pop(k, None)
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == '__main__':
    unittest.main()
