"""Authentication, email/SMS OTP verification, and MongoDB-backed role helpers."""
import hashlib
import hmac
import os
import re
import secrets
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

import httpx
from fastapi import HTTPException, Request

from mongo_store import ensure_indexes, next_id

EMAIL_RE = re.compile(r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$')
PHONE_RE = re.compile(r'^\+?[0-9]{7,15}$')
SESSION_COOKIE = 'prometheus_session'


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def hash_password(password: str) -> str:
    if len(password) < 8 or len(password) > 128:
        raise ValueError('Password must be 8–128 characters long.')
    salt = secrets.token_hex(16)
    dk = hashlib.scrypt(password.encode('utf-8'), salt=salt.encode('utf-8'), n=16384, r=8, p=1)
    return f'{salt}${dk.hex()}'


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected_hex = stored.split('$', 1)
        dk = hashlib.scrypt(password.encode('utf-8'), salt=salt.encode('utf-8'), n=16384, r=8, p=1)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def normalize_email(email: str) -> str:
    val = email.strip().lower()
    if not EMAIL_RE.match(val) or len(val) > 200:
        raise ValueError('Enter a valid email address.')
    return val


def normalize_phone(phone: str) -> str:
    cleaned = re.sub(r'[\s\-().]', '', phone.strip())
    if not PHONE_RE.match(cleaned):
        raise ValueError('Enter a valid phone number (7–15 digits, optional leading +).')
    if not cleaned.startswith('+'):
        cc = (os.getenv('DEFAULT_PHONE_COUNTRY_CODE') or '+91').strip().strip('"\'')
        if not cc.startswith('+'):
            cc = '+' + cc
        if len(cleaned) == 10:
            cleaned = cc + cleaned
        elif len(cleaned) == 11 and cleaned.startswith('0'):
            cleaned = cc + cleaned[1:]
        else:
            cleaned = '+' + cleaned
    return cleaned


def init_auth_tables(db):
    ensure_indexes(db)


def log_audit(db, user_id, actor_email, action, detail=''):
    db.audit_logs.insert_one(
        {
            'id': next_id(db, 'audit_logs'),
            'user_id': user_id,
            'actor_email': actor_email,
            'action': action,
            'detail': detail[:500],
            'created': utcnow().isoformat(),
        }
    )


def create_session(db, user_id: int, days: int = 7) -> str:
    raw = secrets.token_urlsafe(32)
    now = utcnow()
    exp = now + timedelta(days=days)
    db.sessions.insert_one(
        {
            'id': next_id(db, 'sessions'),
            'token_hash': hash_token(raw),
            'user_id': user_id,
            'created': now.isoformat(),
            'expires': exp.isoformat(),
            'revoked': 0,
        }
    )
    db.users.update_one({'id': user_id}, {'$set': {'last_login': now.isoformat()}})
    return raw


def extract_token(request: Request) -> str | None:
    auth = request.headers.get('authorization', '')
    if auth.lower().startswith('bearer '):
        tok = auth[7:].strip()
        if tok:
            return tok
    return request.cookies.get(SESSION_COOKIE)


def is_admin_email(email: str) -> bool:
    raw = os.getenv('ADMIN_EMAILS', '').strip().strip('"\'')
    admins = {e.strip().strip('"\'').lower() for e in raw.split(',') if e.strip()}
    return email.strip().lower() in admins


def resolve_user(db, request: Request):
    token = extract_token(request)
    if not token:
        return None
    sess = db.sessions.find_one({'token_hash': hash_token(token)})
    if not sess or sess.get('revoked'):
        return None
    if datetime.fromisoformat(sess['expires']) <= utcnow():
        return None
    row = db.users.find_one({'id': sess['user_id']})
    if not row or not row.get('is_active'):
        return None
    role = 'admin' if is_admin_email(row.get('email', '')) else row.get('role', 'user')
    return {
        'id': row['id'],
        'name': row['name'],
        'email': row['email'],
        'phone': row['phone'],
        'role': role,
        'email_verified': bool(row.get('email_verified')),
        'phone_verified': bool(row.get('phone_verified')),
        'is_active': bool(row.get('is_active')),
        'created': row['created'],
        'last_login': row.get('last_login'),
    }


def require_user(db, request: Request):
    user = resolve_user(db, request)
    if not user:
        raise HTTPException(401, 'Authentication required. Please sign in.')
    return user


def _send_smtp_sync(recipient: str, subject: str, body: str, code: str = ''):
    host = os.getenv('SMTP_HOST', '').strip()
    port = int((os.getenv('SMTP_PORT') or '587').strip())
    user = os.getenv('SMTP_USER', '').strip()
    password = os.getenv('SMTP_PASS', '').strip()
    if 'gmail' in host.lower():
        password = password.replace(' ', '')
    sender = os.getenv('SMTP_FROM', '').strip() or user or 'noreply@prometheus.local'
    msg = EmailMessage()
    msg['Subject'] = subject
    msg['From'] = sender
    msg['To'] = recipient
    msg.set_content(body)
    if code:
        msg.add_alternative(
            f'''<html><body style="font-family:Segoe UI,Arial,sans-serif;background:#f8fafc;padding:24px;">
            <div style="max-width:460px;margin:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;padding:24px;">
              <h2 style="margin:0 0 8px;color:#0f172a;">Prometheus AI V13</h2>
              <p style="color:#475569;margin:0 0 16px;">Use this 6-digit code to verify your email address:</p>
              <div style="font-size:28px;font-weight:700;letter-spacing:6px;color:#1d4ed8;background:#eff6ff;padding:12px 16px;border-radius:8px;text-align:center;">{code}</div>
              <p style="color:#64748b;font-size:12px;margin:16px 0 0;">This code expires in 10 minutes. If you did not request it, ignore this email.</p>
            </div></body></html>''',
            subtype='html',
        )
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=15) as server:
            if user and password:
                server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            if user and password:
                server.login(user, password)
            server.send_message(msg)


async def _send_https_email(provider: str, api_key: str, recipient: str, subject: str, body: str, code: str) -> None:
    sender = (os.getenv('EMAIL_FROM') or os.getenv('SMTP_FROM') or os.getenv('SMTP_USER') or '').strip()
    html = (
        f'<div style="font-family:Arial,sans-serif;padding:18px;background:#090b10;color:#f5f5f7;border-radius:12px">'
        f'<h2 style="margin:0 0 8px;color:#e2a14d">Prometheus AI V13</h2>'
        f'<p style="margin:0 0 12px">{body}</p>'
        f'<div style="font-size:26px;font-weight:700;letter-spacing:6px;color:#e2a14d">{code}</div>'
        f'</div>'
    )
    async with httpx.AsyncClient(timeout=15) as client:
        if provider == 'brevo':
            if not sender:
                raise ValueError('Set EMAIL_FROM or SMTP_FROM to your verified Brevo sender email.')
            resp = await client.post(
                'https://api.brevo.com/v3/smtp/email',
                headers={'api-key': api_key, 'accept': 'application/json'},
                json={
                    'sender': {'name': 'Prometheus AI V13', 'email': sender},
                    'to': [{'email': recipient}],
                    'subject': subject,
                    'textContent': body,
                    'htmlContent': html,
                },
            )
            resp.raise_for_status()
        elif provider == 'resend':
            from_addr = sender if sender else 'Prometheus AI V13 <onboarding@resend.dev>'
            resp = await client.post(
                'https://api.resend.com/emails',
                headers={'Authorization': f'Bearer {api_key}'},
                json={
                    'from': from_addr,
                    'to': [recipient],
                    'subject': subject,
                    'text': body,
                    'html': html,
                },
            )
            resp.raise_for_status()


async def issue_otp(db, user_id: int, channel: str, target: str) -> dict:
    if channel not in ('email', 'sms', 'login'):
        raise ValueError('Unsupported verification channel.')
    code = f'{secrets.randbelow(900000) + 100000}'
    now = utcnow()
    exp = now + timedelta(minutes=10)
    db.otp_codes.update_many(
        {'user_id': user_id, 'channel': channel, 'consumed': 0},
        {'$set': {'consumed': 1}},
    )
    db.otp_codes.insert_one(
        {
            'id': next_id(db, 'otp_codes'),
            'user_id': user_id,
            'channel': channel,
            'target': target,
            'code_hash': hash_token(code),
            'expires': exp.isoformat(),
            'attempts': 0,
            'consumed': 0,
            'created': now.isoformat(),
        }
    )

    label = 'LOGIN' if channel == 'login' else channel.upper()
    subject = 'Prometheus AI V13 Verification Code' if channel != 'login' else 'Prometheus AI V13 Sign-In OTP'
    message = f'Your Prometheus AI V13 {label} verification code is: {code}. Expires in 10 minutes.'
    delivery_mode = 'sandbox'
    status = 'sandbox_delivered'

    brevo_key = os.getenv('BREVO_API_KEY', '').strip().strip('"\'')
    resend_key = os.getenv('RESEND_API_KEY', '').strip().strip('"\'')
    smtp_host = os.getenv('SMTP_HOST', '').strip()
    smtp_ready = bool(
        smtp_host
        and (
            (os.getenv('SMTP_USER', '').strip() and os.getenv('SMTP_PASS', '').strip())
            or smtp_host in ('localhost', '127.0.0.1')
        )
    )
    if channel in ('email', 'login') and (brevo_key or resend_key):
        provider = 'brevo' if brevo_key else 'resend'
        api_key = brevo_key or resend_key
        try:
            await _send_https_email(provider, api_key, target, subject, message, code)
            delivery_mode = provider
            status = 'sent'
        except httpx.HTTPStatusError as exc:
            err_msg = f'HTTP {exc.response.status_code}'
            try:
                j = exc.response.json()
                err_msg = j.get('message') or err_msg
            except Exception:
                pass
            status = f'{provider}_error:{exc.response.status_code}'
            db.delivery_logs.insert_one(
                {
                    'id': next_id(db, 'delivery_logs'),
                    'user_id': user_id,
                    'channel': channel,
                    'recipient': target,
                    'subject': subject,
                    'preview': f'{provider.title()} delivery failed: {err_msg}'[:300],
                    'status': status,
                    'created': now.isoformat(),
                }
            )
            raise HTTPException(502, f'Failed to send verification email via {provider.title()}: {err_msg}')
        except Exception as exc:
            status = f'{provider}_error:{type(exc).__name__}'
            db.delivery_logs.insert_one(
                {
                    'id': next_id(db, 'delivery_logs'),
                    'user_id': user_id,
                    'channel': channel,
                    'recipient': target,
                    'subject': subject,
                    'preview': f'{provider.title()} delivery failed: {exc}'[:300],
                    'status': status,
                    'created': now.isoformat(),
                }
            )
            raise HTTPException(502, f'Failed to send verification email via {provider.title()}: {exc}')
    elif channel in ('email', 'login') and smtp_ready:
        from starlette.concurrency import run_in_threadpool
        try:
            await run_in_threadpool(_send_smtp_sync, target, subject, message, code)
            delivery_mode = 'smtp'
            status = 'sent'
        except Exception as exc:
            status = f'smtp_error:{type(exc).__name__}'
            db.delivery_logs.insert_one(
                {
                    'id': next_id(db, 'delivery_logs'),
                    'user_id': user_id,
                    'channel': channel,
                    'recipient': target,
                    'subject': subject,
                    'preview': 'SMTP delivery failed',
                    'status': status,
                    'created': now.isoformat(),
                }
            )
            raise HTTPException(502, 'Failed to send verification email via SMTP.')
    elif channel == 'sms' and os.getenv('TWILIO_ACCOUNT_SID') and os.getenv('TWILIO_AUTH_TOKEN') and (os.getenv('TWILIO_VERIFY_SERVICE_SID') or os.getenv('TWILIO_FROM_NUMBER')):
        target = normalize_phone(target)
        sid = os.getenv('TWILIO_ACCOUNT_SID', '').strip().strip('"\'')
        tok = os.getenv('TWILIO_AUTH_TOKEN', '').strip().strip('"\'')
        vsid = os.getenv('TWILIO_VERIFY_SERVICE_SID', '').strip().strip('"\'')
        frm = os.getenv('TWILIO_FROM_NUMBER', '').strip().strip('"\'')
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                if vsid:
                    resp = await client.post(
                        f'https://verify.twilio.com/v2/Services/{vsid}/Verifications',
                        auth=(sid, tok),
                        data={'To': target, 'Channel': 'sms'},
                    )
                    resp.raise_for_status()
                    db.otp_codes.update_one(
                        {'user_id': user_id, 'channel': channel, 'consumed': 0},
                        {'$set': {'code_hash': '__twilio_verify__'}},
                    )
                    delivery_mode = 'twilio_verify'
                else:
                    resp = await client.post(
                        f'https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json',
                        auth=(sid, tok),
                        data={'To': target, 'From': frm, 'Body': message},
                    )
                    resp.raise_for_status()
                    delivery_mode = 'twilio'
            status = 'sent'
        except httpx.HTTPStatusError as exc:
            err_msg = f'HTTP {exc.response.status_code}'
            try:
                j = exc.response.json()
                err_msg = f"({j.get('code')}) {j.get('message')}" if j.get('message') else err_msg
            except Exception:
                pass
            status = f'sms_error:{exc.response.status_code}'
            db.delivery_logs.insert_one(
                {
                    'id': next_id(db, 'delivery_logs'),
                    'user_id': user_id,
                    'channel': channel,
                    'recipient': target,
                    'subject': None,
                    'preview': f'SMS delivery failed: {err_msg}'[:300],
                    'status': status,
                    'created': now.isoformat(),
                }
            )
            raise HTTPException(502, f'Failed to send verification SMS via Twilio: {err_msg}')
        except Exception as exc:
            status = f'sms_error:{type(exc).__name__}'
            db.delivery_logs.insert_one(
                {
                    'id': next_id(db, 'delivery_logs'),
                    'user_id': user_id,
                    'channel': channel,
                    'recipient': target,
                    'subject': None,
                    'preview': 'SMS delivery failed',
                    'status': status,
                    'created': now.isoformat(),
                }
            )
            raise HTTPException(502, 'Failed to send verification SMS via Twilio.')

    preview = message if delivery_mode == 'sandbox' else f'Verification code dispatched to {target}'
    db.delivery_logs.insert_one(
        {
            'id': next_id(db, 'delivery_logs'),
            'user_id': user_id,
            'channel': channel,
            'recipient': target,
            'subject': subject if channel in ('email', 'login') else None,
            'preview': preview,
            'status': status,
            'created': now.isoformat(),
        }
    )
    out = {'sent': True, 'channel': channel, 'target': target, 'delivery': delivery_mode, 'expires_in_seconds': 600}
    if delivery_mode == 'sandbox':
        out['dev_otp'] = code
    return out


def verify_otp(db, user_id: int, channel: str, code: str) -> bool:
    code_clean = re.sub(r'\s+', '', code.strip())
    if not re.match(r'^\d{6}$', code_clean):
        raise HTTPException(400, 'Enter a valid 6-digit verification code.')
    row = db.otp_codes.find_one(
        {'user_id': user_id, 'channel': channel, 'consumed': 0},
        sort=[('id', -1)],
    )
    if not row:
        raise HTTPException(400, f'No active {channel} verification code found. Request a new code.')
    if datetime.fromisoformat(row['expires']) <= utcnow():
        db.otp_codes.update_one({'id': row['id']}, {'$set': {'consumed': 1}})
        raise HTTPException(400, f'The {channel} verification code has expired. Request a new code.')
    if row['attempts'] >= 5:
        db.otp_codes.update_one({'id': row['id']}, {'$set': {'consumed': 1}})
        raise HTTPException(429, 'Too many invalid attempts. Request a new verification code.')
    if row['code_hash'] == '__twilio_verify__':
        sid = os.getenv('TWILIO_ACCOUNT_SID', '').strip().strip('"\'')
        tok = os.getenv('TWILIO_AUTH_TOKEN', '').strip().strip('"\'')
        vsid = os.getenv('TWILIO_VERIFY_SERVICE_SID', '').strip().strip('"\'')
        try:
            vr = httpx.post(
                f'https://verify.twilio.com/v2/Services/{vsid}/VerificationCheck',
                auth=(sid, tok),
                data={'To': normalize_phone(row['target']), 'Code': code_clean},
                timeout=15,
            )
            vr.raise_for_status()
            approved = vr.json().get('status') == 'approved'
        except Exception as exc:
            raise HTTPException(502, f'Twilio Verify check failed: {type(exc).__name__}')
        if not approved:
            db.otp_codes.update_one({'id': row['id']}, {'$inc': {'attempts': 1}})
            raise HTTPException(400, 'Incorrect verification code.')
    elif not hmac.compare_digest(hash_token(code_clean), row['code_hash']):
        db.otp_codes.update_one({'id': row['id']}, {'$inc': {'attempts': 1}})
        raise HTTPException(400, 'Incorrect verification code.')

    db.otp_codes.update_one({'id': row['id']}, {'$set': {'consumed': 1}})
    if channel in ('email', 'login'):
        db.users.update_one({'id': user_id}, {'$set': {'email_verified': 1}})
    else:
        db.users.update_one({'id': user_id}, {'$set': {'phone_verified': 1}})
    return True


def create_login_challenge(db, user_id: int, channel: str = 'login', target: str = '') -> str:
    raw = secrets.token_urlsafe(24)
    now = utcnow()
    exp = now + timedelta(minutes=10)
    db.login_challenges.update_many({'user_id': user_id, 'consumed': 0}, {'$set': {'consumed': 1}})
    db.login_challenges.insert_one(
        {
            'id': next_id(db, 'login_challenges'),
            'token_hash': hash_token(raw),
            'user_id': user_id,
            'channel': channel,
            'target': target,
            'expires': exp.isoformat(),
            'consumed': 0,
            'created': now.isoformat(),
        }
    )
    return raw


def resolve_login_challenge(db, challenge: str):
    row = db.login_challenges.find_one({'token_hash': hash_token(challenge.strip())})
    if not row or row.get('consumed'):
        raise HTTPException(400, 'Login verification session is invalid or expired. Please sign in again.')
    if datetime.fromisoformat(row['expires']) <= utcnow():
        db.login_challenges.update_one({'id': row['id']}, {'$set': {'consumed': 1}})
        raise HTTPException(400, 'Login verification session expired. Please sign in again.')
    user = db.users.find_one({'id': row['user_id']})
    if not user or not user.get('is_active'):
        raise HTTPException(403, 'This account has been suspended.')
    return {
        'cid': row['id'],
        'user_id': row['user_id'],
        'channel': row.get('channel') or 'login',
        'target': row.get('target') or user['email'],
        'expires': row['expires'],
        'consumed': row['consumed'],
        'email': user['email'],
        'phone': user.get('phone', ''),
        'is_active': user['is_active'],
    }
