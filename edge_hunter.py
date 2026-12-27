"""Adversarial Edge-Case Hunter: finds singularities, domain breaks, and extreme failure points using SymPy & Z3."""
import ast
import math
import re

import sympy as sp
from sympy.calculus.util import continuous_domain
import z3

_X = sp.Symbol('x', real=True)
_SAFE_SYMPY = {
    'x': _X,
    'sin': sp.sin,
    'cos': sp.cos,
    'tan': sp.tan,
    'exp': sp.exp,
    'log': sp.log,
    'sqrt': sp.sqrt,
    'Abs': sp.Abs,
    'abs': sp.Abs,
    'pi': sp.pi,
    'E': sp.E,
}


def _collect_denominators(expr) -> list:
    denoms = []
    for node in sp.preorder_traversal(expr):
        if node.is_Pow and node.exp.is_number and node.exp.is_negative:
            denoms.append(node.base)
    return denoms


def _find_numeric_hazards(expr) -> tuple[list[str], list[float], list[dict]]:
    hazards = []
    pole_vals: list[float] = []

    # 1. Division-by-zero denominators
    for denom in _collect_denominators(expr):
        try:
            sols = sp.solve(denom, _X)
            for s in sols:
                if s.is_real is not False:
                    try:
                        fv = float(sp.N(s))
                        if math.isfinite(fv):
                            pole_vals.append(fv)
                            hazards.append(f'Division by zero when `x = {sp.simplify(s)}` (`{denom} = 0`)')
                    except Exception:
                        hazards.append(f'Zero denominator candidate at `{denom} = 0` (`{s}`)')
        except Exception:
            pass

    # 2. Domain restrictions (sqrt, log, tan)
    try:
        dom = continuous_domain(expr, _X, sp.S.Reals)
        if dom != sp.S.Reals:
            hazards.append(f'Restricted real domain (breaks outside): `{dom}`')
    except Exception:
        pass

    # 3. Probe function over bounded grid & check inf/nan/overflow
    lo, hi = -10.0, 10.0
    if pole_vals:
        center = sum(pole_vals) / len(pole_vals)
        span = max(6.0, max(abs(p - center) for p in pole_vals) + 4.0)
        lo, hi = center - span, center + span

    fn = sp.lambdify(_X, expr, modules=['math'])
    series = []
    nan_samples = []
    peak = (0.0, 0.0)
    steps = 80
    for i in range(steps + 1):
        xv = lo + (hi - lo) * i / steps
        if any(abs(xv - p) < 0.12 for p in pole_vals):
            continue
        try:
            yv = fn(xv)
            if isinstance(yv, complex) or not math.isfinite(float(yv)):
                nan_samples.append(round(xv, 3))
            else:
                fy = float(yv)
                if abs(fy) < 1e6:
                    series.append({'x': round(xv, 4), 'y': round(fy, 4)})
                    if abs(fy) > abs(peak[1]):
                        peak = (xv, fy)
        except Exception:
            nan_samples.append(round(xv, 3))

    if nan_samples:
        hazards.append(f'Undefined / complex output sampled near `x` in `{nan_samples[:6]}`')

    # Z3 check for simple rational constraint witness if applicable
    if pole_vals:
        z3_msg = []
        s = z3.Solver()
        zx = z3.Real('x')
        s.add(z3.Or(*[zx == z3.RealVal(round(p, 6)) for p in pole_vals[:4]]))
        if s.check() == z3.sat:
            z3_msg.append(f'Z3 danger witness verified at `x = {s.model().eval(zx)}`')
        hazards.extend(z3_msg)

    return hazards, pole_vals, series


def _analyze_z3_constraints(text: str) -> dict:
    """Analyze comma/newline numeric constraints with Z3 to hunt unsatisfiable/extreme corner cases."""
    parts = [p.strip() for p in re.split(r'[,;\n]+', text) if p.strip()]
    var_names = sorted({m for p in parts for m in re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\b', p) if m not in ('and', 'or', 'not', 'True', 'False')})
    if not var_names:
        raise ValueError('Provide variables in constraints (e.g. "x > 0, x < 10, y == 0").')
    env = {n: z3.Real(n) for n in var_names}

    def parse_rel(expr_s: str):
        tree = ast.parse(expr_s, mode='eval').body
        def eval_ast(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return z3.RealVal(str(n.value))
            if isinstance(n, ast.Name) and n.id in env:
                return env[n.id]
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -eval_ast(n.operand)
            if isinstance(n, ast.BinOp):
                l, r = eval_ast(n.left), eval_ast(n.right)
                if isinstance(n.op, ast.Add): return l + r
                if isinstance(n.op, ast.Sub): return l - r
                if isinstance(n.op, ast.Mult): return l * r
                if isinstance(n.op, ast.Div): return l / r
            if isinstance(n, ast.Compare) and len(n.ops) == 1:
                l, r = eval_ast(n.left), eval_ast(n.comparators[0])
                op = n.ops[0]
                if isinstance(op, ast.Gt): return l > r
                if isinstance(op, ast.GtE): return l >= r
                if isinstance(op, ast.Lt): return l < r
                if isinstance(op, ast.LtE): return l <= r
                if isinstance(op, ast.Eq): return l == r
                if isinstance(op, ast.NotEq): return l != r
            raise ValueError(f'Unsupported constraint syntax: {expr_s!r}')
        return eval_ast(tree)

    s = z3.Solver()
    s.set(timeout=2500)
    for p in parts:
        s.add(parse_rel(p))
    res = s.check()
    if res == z3.unsat:
        return {
            'hazards_found': True,
            'answer': '### Adversarial Edge-Case Hunter (Z3 Constraint Audit)\n\n**Hazard Detected:** Constraints are **mutually unsatisfiable (`UNSAT`)** — no real inputs can satisfy all rules together.\n\n**Inputs tested:** `' + '; '.join(parts) + '`',
            'series': [],
        }
    m = s.model()
    sample = {k: str(m.eval(v, model_completion=True)) for k, v in env.items()}
    return {
        'hazards_found': False,
        'answer': '### Adversarial Edge-Case Hunter (Z3 Constraint Audit)\n\n**Status:** Constraints are **satisfiable (`SAT`)**.\n\n**Feasible Witness:** `' + str(sample) + '`',
        'series': [],
    }


def hunt_edge_cases(query: str) -> dict:
    """Inspect a math expression in x or numeric relational constraints for edge-case hazards."""
    text = str(query or '').strip()
    if not text:
        raise ValueError('Enter a formula in x (e.g. "1 / (x - 2) + sqrt(x)") or constraints (e.g. "x > 5, x < 3").')
    if any(op in text for op in ('>', '<', '==', '!=')):
        return _analyze_z3_constraints(text)

    if '=' in text:
        text = text.split('=', 1)[1].strip()
    try:
        expr = sp.sympify(text, locals=_SAFE_SYMPY, evaluate=True)
    except Exception as e:
        raise ValueError(f'Could not parse formula "{text}": {e}') from e

    extra_syms = [s for s in expr.free_symbols if s != _X]
    if extra_syms:
        raise ValueError(f'Use variable x only in formula mode (found {", ".join(str(s) for s in extra_syms)}).')

    hazards, poles, series = _find_numeric_hazards(expr)
    if hazards:
        bullet_list = '\n'.join(f'- {h}' for h in hazards)
        answer = (
            f'### Adversarial Edge-Case Hunter (`SymPy + Z3`)\n\n'
            f'**Formula analyzed:** `{sp.simplify(expr)}`\n\n'
            f'**Found {len(hazards)} Edge-Case Hazard(s):**\n{bullet_list}'
        )
    else:
        answer = (
            f'### Adversarial Edge-Case Hunter (`SymPy + Z3`)\n\n'
            f'**Formula analyzed:** `{sp.simplify(expr)}`\n\n'
            f'**Status:** No division-by-zero poles or real-domain breaks detected across tested intervals.'
        )
    return {'answer': answer, 'hazards_found': bool(hazards), 'poles': poles, 'series': series}
