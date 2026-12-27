import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import main


class AuthAndPagesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = os.environ.get('PROMETHEUS_DB')
        self.saved_env = {k: os.environ.pop(k, None) for k in ('SMTP_HOST', 'SMTP_USER', 'SMTP_PASS', 'TWILIO_ACCOUNT_SID', 'TWILIO_AUTH_TOKEN')}
        os.environ['PROMETHEUS_DB'] = str(Path(self.tmp.name) / 'auth_test.db')
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if self.old_db is None:
            os.environ.pop('PROMETHEUS_DB', None)
        else:
            os.environ['PROMETHEUS_DB'] = self.old_db
        self.tmp.cleanup()

    def test_pages_serve_and_no_bootstrap_admin(self):
        for route in ('/login', '/login.html', '/user', '/user.html', '/admin', '/admin.html'):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, route)
        # No bootstrap admin account exists
        login = self.client.post(
            '/api/auth/login',
            json={'email': 'admin@prometheus.local', 'password': 'Admin@12345'},
        )
        self.assertEqual(login.status_code, 401)
        self.assertEqual(self.client.get('/api/admin/overview').status_code, 401)

    def test_register_verify_email_sms_and_user_portal(self):
        reg = self.client.post(
            '/api/auth/register',
            json={
                'name': 'Ada Lovelace',
                'email': 'ada@example.com',
                'phone': '+919876543210',
                'password': 'Password123!',
            },
        )
        self.assertEqual(reg.status_code, 200)
        data = reg.json()
        self.assertEqual(data['user']['role'], 'user')
        self.assertFalse(data['user']['email_verified'])
        self.assertFalse(data['user']['phone_verified'])
        email_code = data['email_otp']['dev_otp']
        sms_code = data['sms_otp']['dev_otp']

        bad = self.client.post('/api/auth/verify-email', json={'email': 'ada@example.com', 'code': '000000'})
        self.assertEqual(bad.status_code, 400)

        ve = self.client.post('/api/auth/verify-email', json={'email': 'ada@example.com', 'code': email_code})
        self.assertEqual(ve.status_code, 200)
        self.assertTrue(ve.json()['user']['email_verified'])

        vs = self.client.post('/api/auth/verify-sms', json={'email': 'ada@example.com', 'code': sms_code})
        self.assertEqual(vs.status_code, 200)
        self.assertTrue(vs.json()['user']['phone_verified'])

        run = self.client.post('/api/run', json={'mode': 'logic', 'query': 'A\nA'})
        self.assertEqual(run.status_code, 200)

        act = self.client.get('/api/user/activity')
        self.assertEqual(act.status_code, 200)
        self.assertEqual(len(act.json()['runs']), 1)

        upd = self.client.post(
            '/api/user/profile',
            json={'name': 'Ada L.', 'phone': '+919111122222', 'current_password': '', 'new_password': ''},
        )
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.json()['user']['name'], 'Ada L.')
        self.assertFalse(upd.json()['user']['phone_verified'])

        self.assertEqual(self.client.post('/api/auth/logout', json={}).status_code, 200)
        self.assertEqual(self.client.get('/api/auth/me').status_code, 401)

        # Password reset via SMS OTP
        sms_req = self.client.post('/api/auth/send-sms-otp', json={'email': 'ada@example.com'})
        self.assertEqual(sms_req.status_code, 200)
        rst = self.client.post(
            '/api/auth/reset-password',
            json={
                'email': 'ada@example.com',
                'channel': 'sms',
                'code': sms_req.json()['dev_otp'],
                'new_password': 'NewPassword456!',
            },
        )
        self.assertEqual(rst.status_code, 200)

        # 2-Step Login automatically issues Email OTP and requires verify before session
        step1 = self.client.post('/api/auth/login', json={'email': 'ada@example.com', 'password': 'NewPassword456!'})
        self.assertEqual(step1.status_code, 200)
        s1 = step1.json()
        self.assertTrue(s1['requires_otp'])
        self.assertEqual(self.client.get('/api/auth/me').status_code, 401)

        bad_otp = self.client.post('/api/auth/login-verify', json={'challenge': s1['challenge'], 'code': '000000'})
        self.assertEqual(bad_otp.status_code, 400)

        step2 = self.client.post(
            '/api/auth/login-verify',
            json={'challenge': s1['challenge'], 'code': s1['email_otp']['dev_otp']},
        )
        self.assertEqual(step2.status_code, 200)
        self.assertEqual(self.client.get('/api/auth/me').status_code, 200)

    def test_smtp_email_otp_dispatch_when_configured(self):
        from unittest.mock import MagicMock, patch
        reg = self.client.post(
            '/api/auth/register',
            json={'name': 'SMTP Test', 'email': 'smtp_user@example.com', 'phone': '+919876543211', 'password': 'Password123!'},
        )
        self.assertEqual(reg.status_code, 200)
        old_env = {k: os.environ.get(k) for k in ('SMTP_HOST', 'SMTP_PORT', 'SMTP_USER', 'SMTP_PASS')}
        os.environ['SMTP_HOST'] = 'smtp.gmail.com'
        os.environ['SMTP_PORT'] = '587'
        os.environ['SMTP_USER'] = 'sender@gmail.com'
        os.environ['SMTP_PASS'] = 'abcd efgh ijkl mnop'
        try:
            fake_smtp = MagicMock()
            with patch('auth.smtplib.SMTP', return_value=fake_smtp) as mock_smtp:
                res = self.client.post('/api/auth/send-email-otp', json={'email': 'smtp_user@example.com'})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body['delivery'], 'smtp')
            self.assertNotIn('dev_otp', body)
            mock_smtp.assert_called_once_with('smtp.gmail.com', 587, timeout=15)
            srv = fake_smtp.__enter__.return_value
            srv.login.assert_called_once_with('sender@gmail.com', 'abcdefghijklmnop')
            srv.send_message.assert_called_once()
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_user_management_on_admin_page(self):
        # Register regular user Bob -> cannot access /api/admin/* (403)
        old_admins = os.environ.pop('ADMIN_EMAILS', None)
        try:
            bob = self.client.post(
                '/api/auth/register',
                json={'name': 'Bob Researcher', 'email': 'bob@example.com', 'phone': '+14155550101', 'password': 'Password123!'},
            )
            self.assertEqual(bob.status_code, 200)
            self.assertEqual(bob.json()['user']['role'], 'user')
            bob_id = bob.json()['user']['id']
            self.assertEqual(self.client.get('/api/admin/overview').status_code, 403)
            self.assertEqual(self.client.get('/api/admin/users').status_code, 403)

            # Configure ADMIN_EMAILS and register Admin Alice
            os.environ['ADMIN_EMAILS'] = 'alice@example.com'
            alice = self.client.post(
                '/api/auth/register',
                json={'name': 'Alice Scientist', 'email': 'alice@example.com', 'phone': '+14155550102', 'password': 'Password123!'},
            )
            self.assertEqual(alice.status_code, 200)
            self.assertEqual(alice.json()['user']['role'], 'admin')
            alice_id = alice.json()['user']['id']

            ov = self.client.get('/api/admin/overview')
            self.assertEqual(ov.status_code, 200)
            self.assertEqual(ov.json()['metrics']['total_users'], 2)

            # Cannot self-suspend, self-demote, or self-delete
            self.assertEqual(
                self.client.post(f'/api/admin/users/{alice_id}/update', json={'is_active': 0}).status_code,
                400,
            )
            self.assertEqual(
                self.client.post(f'/api/admin/users/{alice_id}/update', json={'role': 'user'}).status_code,
                400,
            )
            self.assertEqual(self.client.delete(f'/api/admin/users/{alice_id}').status_code, 400)

            upd = self.client.post(
                f'/api/admin/users/{bob_id}/update',
                json={'role': 'admin', 'email_verified': 1, 'phone_verified': 1, 'is_active': 0},
            )
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()['user']['role'], 'admin')
            self.assertTrue(upd.json()['user']['email_verified'])
            self.assertFalse(upd.json()['user']['is_active'])

            delete = self.client.delete(f'/api/admin/users/{bob_id}')
            self.assertEqual(delete.status_code, 200)
        finally:
            if old_admins is None:
                os.environ.pop('ADMIN_EMAILS', None)
            else:
                os.environ['ADMIN_EMAILS'] = old_admins


if __name__ == '__main__':
    unittest.main()
