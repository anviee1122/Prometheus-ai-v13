"""No-code IF/AND/THEN safety rule builder verified with Z3 SMT solver."""
import re

import z3

_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,39}$')
_NUM_RE = re.compile(r'^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$')
_OPS = {'>', '>=', '<', '<=', '==', '!='}


def _clean_ident(raw: str, label: str) -> str:
    s = re.sub(r'\s+', '_', str(raw or '').strip())
    if not _IDENT_RE.match(s):
        raise ValueError(f'{label} must be a valid name (letters, numbers, underscore), got {raw!r}.')
    return s


def _parse_literal(raw) -> tuple[str, object]:
    if isinstance(raw, bool):
        return 'bool', raw
    s = str(raw if raw is not None else '').strip()
    low = s.lower()
    if low in ('true', 'false'):
        return 'bool', low == 'true'
    if _NUM_RE.match(s):
        return 'real', s
    raise ValueError(f'Value {raw!r} must be a number or true/false.')


def _infer_var_kinds(rules: list[dict], test_inputs: dict) -> dict[str, str]:
    kinds: dict[str, str] = {}

    def record(name: str, kind: str):
        prev = kinds.get(name)
        if prev and prev != kind:
            raise ValueError(f"Variable '{name}' cannot be used as both numeric and boolean.")
        kinds[name] = kind

    for r in rules:
        clauses = [(r.get('c1_var'), r.get('c1_op', '>'), r.get('c1_val'))]
        if str(r.get('c2_var') or '').strip():
            clauses.append((r.get('c2_var'), r.get('c2_op', '>'), r.get('c2_val')))
        for var_raw, op, val_raw in clauses:
            v = _clean_ident(var_raw, 'Condition variable')
            if op not in _OPS:
                raise ValueError(f'Unsupported operator: {op!r}')
            vkind, _ = _parse_literal(val_raw)
            if op in ('>', '>=', '<', '<=') and vkind != 'real':
                raise ValueError(f"Operator '{op}' requires a numeric value for '{v}'.")
            record(v, 'real' if op in ('>', '>=', '<', '<=') else vkind)

        avar = _clean_ident(r.get('action_var'), 'Action variable')
        akind, _ = _parse_literal(r.get('action_val'))
        record(avar, akind)

    for k, val in (test_inputs or {}).items():
        v = _clean_ident(k, 'Scenario variable')
        tkind, _ = _parse_literal(val)
        record(v, tkind)

    return kinds


def _z3_vars(kinds: dict[str, str]) -> dict[str, object]:
    return {k: (z3.Bool(k) if t == 'bool' else z3.Real(k)) for k, t in kinds.items()}


def _build_cmp(sym, kind: str, op: str, raw_val):
    vkind, parsed = _parse_literal(raw_val)
    if vkind != kind:
        raise ValueError('Mismatched variable/value type.')
    lit = z3.BoolVal(parsed) if kind == 'bool' else z3.RealVal(parsed)
    if op == '>':
        return sym > lit
    if op == '>=':
        return sym >= lit
    if op == '<':
        return sym < lit
    if op == '<=':
        return sym <= lit
    if op == '==':
        return sym == lit
    return sym != lit


def _format_model_val(val) -> str:
    if z3.is_bool(val):
        return 'true' if z3.is_true(val) else 'false'
    if isinstance(val, z3.RatNumRef):
        f = float(val.numerator_as_long()) / float(val.denominator_as_long())
        return str(int(f)) if f.is_integer() else f'{f:.4g}'
    return str(val)


def _describe_rule(idx: int, r: dict) -> str:
    label = str(r.get('name') or f'Rule {idx + 1}').strip()
    c1 = f"{_clean_ident(r['c1_var'], 'Condition')} {r.get('c1_op', '>')} {r['c1_val']}"
    c2 = ''
    if str(r.get('c2_var') or '').strip():
        c2 = f" AND {_clean_ident(r['c2_var'], 'Condition')} {r.get('c2_op', '>')} {r['c2_val']}"
    act = f"{_clean_ident(r['action_var'], 'Action')} = {r['action_val']}"
    return f'{label}: IF {c1}{c2} THEN {act}'


def verify_safety_rules(rules: list[dict], test_inputs: dict | None = None) -> dict:
    """Use Z3 to detect rule conflicts, unreachable conditions, and test-scenario triggers."""
    if not isinstance(rules, list) or not (1 <= len(rules) <= 30):
        raise ValueError('Provide between 1 and 30 rules to verify.')

    clean_inputs = {}
    for k, v in (test_inputs or {}).items():
        if str(k or '').strip() and str(v if v is not None else '').strip() != '':
            clean_inputs[_clean_ident(k, 'Scenario variable')] = v

    kinds = _infer_var_kinds(rules, clean_inputs)
    syms = _z3_vars(kinds)

    compiled = []
    for idx, r in enumerate(rules):
        v1 = _clean_ident(r['c1_var'], 'Condition variable')
        conds = [_build_cmp(syms[v1], kinds[v1], r.get('c1_op', '>'), r['c1_val'])]
        cond_vars = [v1]
        if str(r.get('c2_var') or '').strip():
            v2 = _clean_ident(r['c2_var'], 'Condition variable')
            conds.append(_build_cmp(syms[v2], kinds[v2], r.get('c2_op', '>'), r['c2_val']))
            cond_vars.append(v2)
        avar = _clean_ident(r['action_var'], 'Action variable')
        act_expr = _build_cmp(syms[avar], kinds[avar], '==', r['action_val'])
        compiled.append(
            {
                'idx': idx,
                'label': str(r.get('name') or f'Rule {idx + 1}').strip(),
                'text': _describe_rule(idx, r),
                'cond': z3.And(*conds) if len(conds) > 1 else conds[0],
                'action': act_expr,
                'action_var': avar,
                'action_val': str(r['action_val']).strip().lower(),
                'cond_vars': list(dict.fromkeys(cond_vars)),
            }
        )

    unreachable = []
    for c in compiled:
        s = z3.Solver()
        s.set(timeout=2000)
        s.add(c['cond'])
        if s.check() == z3.unsat:
            unreachable.append({'rule_index': c['idx'], 'rule': c['text'], 'reason': 'Conditions are mutually impossible and can never trigger.'})

    conflicts = []
    for i in range(len(compiled)):
        for j in range(i + 1, len(compiled)):
            ri, rj = compiled[i], compiled[j]
            sa = z3.Solver()
            sa.set(timeout=2000)
            sa.add(ri['action'], rj['action'])
            if sa.check() != z3.unsat:
                continue
            sc = z3.Solver()
            sc.set(timeout=2000)
            sc.add(ri['cond'], rj['cond'])
            if sc.check() == z3.sat:
                m = sc.model()
                watched = list(dict.fromkeys(ri['cond_vars'] + rj['cond_vars']))
                witness = {}
                for vn in watched:
                    val = m.eval(syms[vn], model_completion=True)
                    witness[vn] = _format_model_val(val)
                conflicts.append(
                    {
                        'rule_a': ri['text'],
                        'rule_b': rj['text'],
                        'witness': witness,
                        'reason': f"Both fire together when {witness} and assign conflicting values to {ri['action_var']}.",
                    }
                )

    triggered = []
    scenario_conflicts = []
    if clean_inputs:
        input_constraints = [_build_cmp(syms[k], kinds[k], '==', v) for k, v in clean_inputs.items()]
        fired_actions: dict[str, set[str]] = {}
        for c in compiled:
            st = z3.Solver()
            st.set(timeout=2000)
            st.add(*input_constraints, c['cond'])
            if st.check() == z3.sat:
                triggered.append({'rule': c['text'], 'action': f"{c['action_var']} = {c['action_val']}"})
                fired_actions.setdefault(c['action_var'], set()).add(c['action_val'])
        for avar, vals in fired_actions.items():
            if len(vals) > 1:
                scenario_conflicts.append(f"Scenario triggers conflicting {avar} values: {', '.join(sorted(vals))}")

    consistent = len(conflicts) == 0 and len(unreachable) == 0
    if conflicts:
        meter = {
            'label': f'{len(conflicts)} Rule Conflict(s) Caught',
            'tone': 'contradicted',
            'score': 100,
            'engine': 'Z3 Rule Verifier',
            'risk': 'Contradictory Guardrails',
            'summary': conflicts[0]['reason'],
        }
    elif unreachable:
        meter = {
            'label': f'{len(unreachable)} Unreachable Rule(s)',
            'tone': 'caution',
            'score': 78,
            'engine': 'Z3 Rule Verifier',
            'risk': 'Dead Rule Detected',
            'summary': unreachable[0]['reason'],
        }
    else:
        meter = {
            'label': 'Z3 Rules Verified Consistent',
            'tone': 'proved',
            'score': 100,
            'engine': 'Z3 Rule Verifier',
            'risk': 'None (Conflict-Free)',
            'summary': f'Z3 proved all {len(compiled)} rule(s) are reachable and free of overlapping contradictions.',
        }

    return {
        'consistent': consistent,
        'rules_checked': len(compiled),
        'conflicts': conflicts,
        'unreachable': unreachable,
        'triggered': triggered,
        'scenario_conflicts': scenario_conflicts,
        'verification_meter': meter,
    }
