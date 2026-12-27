"""Plain-English Argument Critic: translates prose arguments into Z3 logic and human-readable counterexamples."""
import json
import re


def _normalize_clause(s: str) -> str:
    s = re.sub(r'\s+', ' ', str(s or '').strip()).rstrip('.?!,;:')
    return s


def _strip_negation(clause: str) -> tuple[str, bool]:
    c = _normalize_clause(clause)
    low = c.lower()
    patterns = (
        (r'^it is not the case that\s+(.+)$', 1),
        (r'^not\s+(.+)$', 1),
        (r'^(.+?)\s+does not\s+(.+)$', 2),
        (r'^(.+?)\s+do not\s+(.+)$', 2),
        (r'^(.+?)\s+is not\s+(.+)$', 2),
        (r'^(.+?)\s+are not\s+(.+)$', 2),
        (r'^(.+?)\s+cannot\s+(.+)$', 2),
    )
    for idx, (pat, mode) in enumerate(patterns):
        m = re.match(pat, low, re.I)
        if m:
            if mode == 1:
                return _normalize_clause(c[m.start(1):m.end(1)]), True
            subj = c[m.start(1):m.end(1)].strip()
            rest = c[m.start(2):m.end(2)].strip()
            verb_word = ' is ' if idx in (4, 5) else (' can ' if idx == 6 else ' ')
            if idx == 5:
                verb_word = ' are '
            return _normalize_clause(f'{subj}{verb_word}{rest}'), True
    return c, False


def _deterministic_english_parse(text: str) -> dict | None:
    """Fallback parser for common English conditional/premise-conclusion paragraphs."""
    raw = str(text or '').strip()
    parts = [p.strip() for p in re.split(r'(?<=[.?!;])\s+|\n+', raw) if p.strip()]
    if len(parts) < 2:
        # Try splitting explicit 'if ..., then ...; ... therefore ...' single sentence
        m_th = re.split(r',?\s*\b(?:therefore|thus|hence|so|it follows that)\b[,:\s]+', raw, maxsplit=1, flags=re.I)
        if len(m_th) == 2:
            parts = [p.strip() for p in re.split(r'(?<=[.;])\s+|\n+', m_th[0]) if p.strip()] + ['Therefore ' + m_th[1].strip()]
    if len(parts) < 2:
        return None

    legend: dict[str, str] = {}
    clause_map: dict[str, str] = {}

    def sym_for(raw_clause: str) -> str:
        base, negated = _strip_negation(raw_clause)
        key = re.sub(r'[^a-z0-9 ]+', '', base.lower()).strip()
        # Handle simple tense agreement like "it rains" vs "it rained" / "rains"
        if key not in clause_map:
            for existing_k, existing_sym in list(clause_map.items()):
                if existing_k == key or existing_k.rstrip('s') == key.rstrip('s') or (len(key) > 5 and (key in existing_k or existing_k in key)):
                    return f'not({existing_sym})' if negated else existing_sym
            sym = f'P{len(clause_map) + 1}'
            clause_map[key] = sym
            legend[sym] = base
        sym = clause_map[key]
        return f'not({sym})' if negated else sym

    def sentence_to_expr(sent: str) -> str:
        s = re.sub(r'^(?:premise\s*\d*|suppose|assume|given(?:\s+that)?|since|because|therefore|thus|hence|so|consequently|it(?:\s+must)?\s+follows?\s+that|conclusion)\s*[:,]?\s*', '', sent.strip(), flags=re.I)
        s = _normalize_clause(s)
        m_if = re.match(r'^(?:if|whenever)\s+(.+?)(?:,\s*then|\bthen\b|,)\s+(.+)$', s, re.I)
        if m_if:
            ant, cons = m_if.group(1), m_if.group(2)
            ant_parts = [p.strip() for p in re.split(r'\s+\band\b\s+', ant, flags=re.I) if p.strip()]
            ant_expr = ' and '.join(sym_for(p) for p in ant_parts) if len(ant_parts) > 1 else sym_for(ant)
            return f'implies({ant_expr}, {sym_for(cons)})'
        and_parts = [p.strip() for p in re.split(r'\s+\band\b\s+', s, flags=re.I) if p.strip()]
        if len(and_parts) > 1:
            return ' and '.join(sym_for(p) for p in and_parts)
        or_parts = [p.strip() for p in re.split(r'\s+\bor\b\s+', s, flags=re.I) if p.strip()]
        if len(or_parts) > 1:
            return ' or '.join(sym_for(p) for p in or_parts)
        return sym_for(s)

    exprs = [sentence_to_expr(p) for p in parts]
    if len(exprs) < 2 or not legend:
        return None
    return {'legend': legend, 'premises': exprs[:-1], 'conclusion': exprs[-1], 'parser': 'deterministic'}


def _parse_counterexample(z3_output: str, legend: dict[str, str]) -> list[str]:
    m = re.search(r'Counterexample:\s*\[([^\]]*)\]', z3_output)
    if not m:
        return []
    stories = []
    for item in m.group(1).split(','):
        if '=' not in item:
            continue
        var, val = [x.strip() for x in item.split('=', 1)]
        meaning = legend.get(var, var)
        is_true = val.lower() == 'true'
        stories.append(f"- **{var}** (`{meaning}`) = **{'TRUE' if is_true else 'FALSE'}**")
    return stories


def _build_logic_graph(premises: list[str], conclusion: str) -> list[dict]:
    graph = []
    for expr in premises:
        m = re.match(r'^implies\(\s*([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s*\)$', expr.strip())
        if m:
            graph.append({'source': m.group(1), 'relation': 'implies', 'target': m.group(2)})
    if not graph:
        for idx, p in enumerate(premises[:6]):
            graph.append({'source': f'Premise {idx + 1}: {p[:30]}', 'relation': 'supports?', 'target': f'Claim: {conclusion[:30]}'})
    return graph[:12]


async def critique_english_argument(text: str, ai_fn, logic_fn) -> dict:
    """Translate a plain-English argument into Z3 logic, verify validity, and explain counterexamples."""
    parsed = None
    parser_used = 'llm+z3'

    if ai_fn is not None:
        system = (
            'Convert the user English argument into formal Boolean logic for a Z3 solver. '
            'Return ONLY strict JSON: {"legend": {"P": "English proposition"}, "premises": ["implies(P, Q)", "Q"], "conclusion": "P"}. '
            'Use only variable names matching [A-Za-z_][A-Za-z0-9_]* and operators: and, or, not(...), implies(a,b), iff(a,b), xor(a,b). '
            'Reuse identical variable letters for identical meanings. Never include markdown fences or commentary.'
        )
        try:
            raw = await ai_fn(system, text)
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', str(raw or '').strip())
            candidate = json.loads(cleaned)
            if (
                isinstance(candidate, dict)
                and isinstance(candidate.get('legend'), dict)
                and isinstance(candidate.get('premises'), list)
                and candidate['premises']
                and isinstance(candidate.get('conclusion'), str)
            ):
                parsed = candidate
        except Exception:
            parsed = None

    if parsed is None:
        parsed = _deterministic_english_parse(text)
        parser_used = 'local+z3'

    if not parsed:
        raise ValueError('Could not extract premises and conclusion. Write 2+ sentences (e.g. "If it rains, the ground is wet. The ground is wet. Therefore, it rained.").')

    legend = {str(k): str(v) for k, v in parsed['legend'].items()}
    premises = [str(p).strip() for p in parsed['premises'] if str(p).strip()]
    conclusion = str(parsed['conclusion']).strip()

    try:
        z3_result = logic_fn('\n'.join(premises + [conclusion]))
    except Exception:
        # Retry with deterministic fallback if LLM emitted unsupported Z3 syntax
        fallback = _deterministic_english_parse(text)
        if not fallback:
            raise
        legend = fallback['legend']
        premises = fallback['premises']
        conclusion = fallback['conclusion']
        parser_used = 'local+z3'
        z3_result = logic_fn('\n'.join(premises + [conclusion]))

    entailed = z3_result.startswith('Entailed')
    ce_lines = _parse_counterexample(z3_result, legend) if not entailed else []
    legend_lines = [f'- `{k}` = "{v}"' for k, v in legend.items()]
    formula_block = '\n'.join([f'Premise {i + 1}: {p}' for i, p in enumerate(premises)] + [f'Conclusion: {conclusion}'])

    sections = [
        '### Plain-English Argument Critic (Z3 Formal Proof)',
        f'**Verdict:** `{z3_result}`  *(Extractor: `{parser_used}`)*',
        '#### Extracted Propositions\n' + '\n'.join(legend_lines),
        '#### Z3 Formal Translation\n```\n' + formula_block + '\n```',
    ]
    if entailed:
        sections.append('#### Formal Explanation\nEvery truth assignment that satisfies all supplied premises also forces the conclusion to be **TRUE**. No counterexample exists.')
    elif ce_lines:
        sections.append('#### Concrete Counterexample Scenario (Why the Argument Fails)\nZ3 proved the conclusion can be **FALSE** even while every premise is **TRUE** under this scenario:\n' + '\n'.join(ce_lines))

    return {
        'answer': '\n\n'.join(sections),
        'z3_result': z3_result,
        'entailed': entailed,
        'legend': legend,
        'premises': premises,
        'conclusion': conclusion,
        'graph': _build_logic_graph(premises, conclusion),
    }
