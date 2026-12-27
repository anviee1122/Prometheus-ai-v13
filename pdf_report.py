"""Formatted research & verification PDF generator using fpdf2."""
import base64
from datetime import datetime, timezone
from io import BytesIO
import re

from fpdf import FPDF

_UNICODE_SUBS = {
    '\u2192': '->',
    '\u2190': '<-',
    '\u22a2': '|-',
    '\u2014': '--',
    '\u2013': '-',
    '\u2026': '...',
    '\u2022': '*',
    '\u2726': '*',
    '\u2295': '[+]',
    '\u222b': 'int',
    '\u223f': '~',
    '\u221a': 'sqrt',
    '\u2264': '<=',
    '\u2265': '>=',
    '\u2260': '!=',
    '\u2248': '~=',
    '\u00d7': 'x',
    '\u03b1': 'alpha',
    '\u03b2': 'beta',
    '\u03b3': 'gamma',
    '\u03b4': 'delta',
    '\u0394': 'Delta',
    '\u03b8': 'theta',
    '\u03bb': 'lambda',
    '\u03bc': 'mu',
    '\u03c0': 'pi',
    '\u03c3': 'sigma',
    '\u2018': "'",
    '\u2019': "'",
    '\u201c': '"',
    '\u201d': '"',
}

_TONE_RGB = {
    'proved': (16, 150, 102),
    'verified': (2, 132, 199),
    'caution': (217, 119, 6),
    'contradicted': (225, 29, 72),
    'llm_only': (100, 116, 139),
}


def _safe_text(text: str) -> str:
    s = str(text or '')
    for src, dst in _UNICODE_SUBS.items():
        s = s.replace(src, dst)
    # Break ultra-long unspaced tokens so FPDF multi_cell never fails horizontally
    s = re.sub(r'(\S{70})', r'\1 ', s)
    return s.encode('latin-1', 'replace').decode('latin-1')


class _ReportPDF(FPDF):
    def footer(self):
        self.set_y(-13)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(120, 130, 145)
        self.cell(0, 8, f'Prometheus AI V13 · Research & Verification Report · Page {self.page_no()}', align='C')


def _decode_chart_png(data_url: str | None) -> BytesIO | None:
    if not data_url or not isinstance(data_url, str):
        return None
    m = re.match(r'^data:image/png;base64,([A-Za-z0-9+/=\s]+)$', data_url.strip())
    if not m:
        return None
    try:
        raw = base64.b64decode(m.group(1), validate=True)
        if len(raw) < 16 or len(raw) > 2 * 1024 * 1024:
            return None
        return BytesIO(raw)
    except Exception:
        return None


def _mc(pdf: FPDF, h: float, text: str, **kw):
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, h, _safe_text(text), new_x='LMARGIN', new_y='NEXT', **kw)


def _write_section_heading(pdf: FPDF, title: str):
    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(24, 34, 52)
    pdf.cell(pdf.epw, 7, _safe_text(title), new_x='LMARGIN', new_y='NEXT')
    pdf.set_draw_color(215, 222, 232)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(2)


def build_research_pdf(payload: dict) -> bytes:
    """Render structured findings, trust meter, steps, chart PNG, and citations into a PDF byte stream."""
    pdf = _ReportPDF(orientation='P', unit='mm', format='A4')
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(15, 14, 15)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(14, 18, 28)
    pdf.rect(0, 0, pdf.w, 28, style='F')
    pdf.set_xy(15, 7)
    pdf.set_font('Helvetica', 'B', 15)
    pdf.set_text_color(226, 161, 77)
    pdf.cell(pdf.epw, 7, 'PROMETHEUS AI V13', new_x='LMARGIN', new_y='NEXT')
    pdf.set_x(15)
    pdf.set_font('Helvetica', '', 9.5)
    pdf.set_text_color(225, 232, 242)
    mode = str(payload.get('mode') or 'research').upper()
    dur = payload.get('duration_ms')
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    sub = f'Research & Verification Report  |  Mode: {mode}  |  Generated: {stamp}'
    if dur is not None:
        sub += f'  |  Latency: {dur} ms'
    pdf.cell(pdf.epw, 6, _safe_text(sub), new_x='LMARGIN', new_y='NEXT')
    pdf.set_y(33)

    # Query block
    query = str(payload.get('query') or '').strip()
    if query:
        _write_section_heading(pdf, 'Prompt / Input Query')
        pdf.set_fill_color(246, 248, 252)
        pdf.set_font('Helvetica', '', 10)
        pdf.set_text_color(30, 41, 59)
        _mc(pdf, 5.5, query, fill=True)

    # Verification / Trust Meter
    meter = payload.get('verification_meter')
    if isinstance(meter, dict) and meter.get('label'):
        _write_section_heading(pdf, 'Verification & Trust Meter')
        r, g, b = _TONE_RGB.get(str(meter.get('tone', '')), (100, 116, 139))
        pdf.set_draw_color(r, g, b)
        pdf.set_fill_color(249, 250, 252)
        pdf.set_font('Helvetica', 'B', 10.5)
        pdf.set_text_color(r, g, b)
        score = meter.get('score', '')
        head_line = f"{meter.get('label')} ({score}%)"
        if meter.get('engine'):
            head_line += f"  |  Engine: {meter.get('engine')}"
        if meter.get('risk'):
            head_line += f"  |  Risk: {meter.get('risk')}"
        _mc(pdf, 6, head_line, border=1, fill=True)
        if meter.get('summary'):
            pdf.set_font('Helvetica', '', 9.5)
            pdf.set_text_color(51, 65, 85)
            _mc(pdf, 5, meter.get('summary'))

    # Orchestration Steps
    steps = payload.get('steps') or []
    if steps:
        _write_section_heading(pdf, 'Execution Trace')
        pdf.set_font('Helvetica', '', 9.5)
        pdf.set_text_color(51, 65, 85)
        line = '  ->  '.join(f"{idx + 1}. {s.get('mode', '?')} ({s.get('status', '?')})" for idx, s in enumerate(steps))
        _mc(pdf, 5.5, line)

    # Answer / Findings
    _write_section_heading(pdf, 'Analysis & Findings')
    answer = str(payload.get('answer') or '')
    in_code = False
    for raw_line in answer.splitlines():
        line = raw_line.rstrip()
        if line.strip().startswith('```'):
            in_code = not in_code
            continue
        if not line.strip():
            pdf.ln(2)
            continue
        if in_code:
            pdf.set_font('Courier', '', 9)
            pdf.set_fill_color(244, 246, 250)
            pdf.set_text_color(30, 41, 59)
            _mc(pdf, 4.8, line, fill=True)
            continue
        m_head = re.match(r'^#{1,6}\s+(.*)$', line.strip())
        if m_head:
            pdf.ln(1)
            pdf.set_font('Helvetica', 'B', 10.5)
            pdf.set_text_color(15, 23, 42)
            _mc(pdf, 6, m_head.group(1).replace('**', ''))
        else:
            clean = line.replace('**', '')
            if clean.lstrip().startswith('|'):
                pdf.set_font('Courier', '', 8.5)
                pdf.set_text_color(30, 41, 59)
                _mc(pdf, 4.8, clean)
            else:
                pdf.set_font('Helvetica', '', 10)
                pdf.set_text_color(30, 41, 59)
                _mc(pdf, 5.3, clean)

    # Embedded Visualization PNG
    chart_stream = _decode_chart_png(payload.get('chart_png'))
    if chart_stream is not None:
        _write_section_heading(pdf, 'Generated Chart / Visual')
        try:
            pdf.set_x(pdf.l_margin)
            pdf.image(chart_stream, w=175)
        except Exception:
            pdf.set_font('Helvetica', 'I', 9)
            pdf.set_text_color(120, 130, 145)
            pdf.cell(pdf.epw, 6, 'Chart image could not be embedded.', new_x='LMARGIN', new_y='NEXT')

    # Citations / References
    papers = payload.get('papers') or []
    if papers:
        _write_section_heading(pdf, f'References & Retrieved Sources ({len(papers)})')
        for idx, p in enumerate(papers):
            title = str(p.get('title') or 'Untitled source')
            year = f" ({p.get('year')})" if p.get('year') else ''
            pdf.set_font('Helvetica', 'B', 9.5)
            pdf.set_text_color(15, 23, 42)
            _mc(pdf, 5, f'[{idx + 1}] {title}{year}')
            if p.get('url'):
                pdf.set_font('Helvetica', 'I', 8.5)
                pdf.set_text_color(37, 99, 235)
                _mc(pdf, 4.5, str(p['url']))
            excerpt = str(p.get('excerpt') or '').strip()
            if excerpt:
                pdf.set_font('Helvetica', '', 8.8)
                pdf.set_text_color(71, 85, 105)
                _mc(pdf, 4.5, excerpt[:450])
            pdf.ln(1.5)

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytearray, bytes)) else str(out).encode('latin-1')
