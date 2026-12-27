"""Local symbolic math, calculus, regression, and analytical curve simulation."""

from __future__ import annotations

import ast
import math

from smart_parse import parse_lab_json_or_friendly


def compute(mode, q):
    if mode in ('math', 'symbolic_solve'):
        import sympy as s

        def parse(n):
            if isinstance(n, ast.Constant) and type(n.value) in (int, float) and abs(n.value) < 1e9:
                return s.Rational(str(n.value))
            if isinstance(n, ast.Name) and n.id in ('x', 'y', 'z'):
                return s.Symbol(n.id)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -parse(n.operand)
            if isinstance(n, ast.BinOp):
                a, b = parse(n.left), parse(n.right)
                if isinstance(n.op, ast.Add):
                    return a + b
                if isinstance(n.op, ast.Sub):
                    return a - b
                if isinstance(n.op, ast.Mult):
                    return a * b
                if isinstance(n.op, ast.Div):
                    return a / b
                if isinstance(n.op, ast.Pow) and b.is_Integer and abs(b) <= 8:
                    return a ** b
            raise ValueError('Use arithmetic, x/y/z and integer powers up to 8 (for example: x**2 + 3*x).')

        expr_text = (q or '').strip().replace('^', '**')
        if len(expr_text) > 200:
            raise ValueError('Expression too long')
        a = parse(ast.parse(expr_text, mode='eval').body)
        x = s.Symbol('x')
        simp = s.simplify(a)
        deriv = s.diff(a, x)

        if mode == 'math':
            pts = []
            if a.free_symbols <= {x}:
                f = s.lambdify(x, a, 'math')
                for i in range(101):
                    xv = -5.0 + 0.1 * i
                    try:
                        yv = float(f(xv))
                        if math.isfinite(yv) and abs(yv) < 1e6:
                            pts.append({'x': xv, 'y': yv})
                    except Exception:
                        pass
            return (
                f'Summary: Simplified expression is {simp}, and its slope (derivative) is {deriv}.\n\n'
                f'Simplified: {simp}\n\nDerivative with respect to x: {deriv}',
                pts,
            )

        integ = s.integrate(a, x)
        roots_txt = 'n/a (multivariate or non-polynomial)'
        pts = []
        if a.free_symbols <= {x}:
            try:
                roots = s.solve(a, x)[:6]
                roots_txt = ', '.join(str(r) for r in roots) if roots else 'none'
            except Exception:
                roots_txt = 'unable to solve symbolically'
            f = s.lambdify(x, a, 'math')
            for i in range(101):
                xv = -5.0 + 0.1 * i
                try:
                    yv = float(f(xv))
                    if math.isfinite(yv) and abs(yv) < 1e6:
                        pts.append({'x': xv, 'y': yv})
                except Exception:
                    pass
        return (
            f'Summary: Roots at {roots_txt}; derivative {deriv}; area formula {integ} + C.\n\n'
            f'Simplified: {simp}\n\nDerivative (d/dx): {deriv}\n\nIndefinite integral: {integ} + C\n\nRoots (expr = 0): {roots_txt}',
            pts,
        )

    if mode == 'ml':
        import numpy as np
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_squared_error, r2_score
        from sklearn.model_selection import train_test_split

        d = parse_lab_json_or_friendly('ml', q)
        x = np.asarray(d['x'], dtype=float).reshape(-1, 1)
        y = np.asarray(d['y'], dtype=float)
        if not 10 <= len(x) <= 500 or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Provide 10–500 finite paired observations.')
        a, b, c, e = train_test_split(x, y, test_size=.3, random_state=42)
        m = LinearRegression().fit(a, c)
        p = m.predict(b)
        r2 = r2_score(e, p)
        mse = mean_squared_error(e, p)
        order = np.argsort(b.ravel())
        pts = [{'x': float(b.ravel()[i]), 'y': float(p[i])} for i in order]
        return (
            f'Summary: Fitted line y = {m.coef_[0]:.4g}x + {m.intercept_:.4g} explains {r2 * 100:.1f}% of test variance (R²={r2:.4g}).\n\n'
            f'Linear regression; held-out test set: {len(e)} observations.\n\n'
            f'Slope: {m.coef_[0]:.6g}\n\nIntercept: {m.intercept_:.6g}\n\nMSE: {mse:.6g}\n\nR²: {r2:.6g}',
            pts,
        )

    if mode == 'simulation':
        parts = (q or '').strip().lower().split()
        if not parts:
            raise ValueError('Use decay, oscillation, or logistic followed by a parameter (0 to 10).')
        model = 'decay' if len(parts) == 1 else parts[0]
        k = float(parts[-1])
        if not math.isfinite(k) or not 0 <= k <= 10:
            raise ValueError('Parameter must be between 0 and 10')
        funcs = {
            'decay': lambda t: math.exp(-k * t),
            'oscillation': lambda t: math.cos(k * t),
            'logistic': lambda t: 1 / (1 + 9 * math.exp(-k * t)),
        }
        if model not in funcs:
            raise ValueError('Use decay, oscillation or logistic followed by parameter.')
        return (
            f'Summary: Simulated "{model}" curve with rate k={k:g} over t = 0..10.\n\n'
            f'Executed {model} analytical model; not empirical evidence.',
            [{'x': i / 10, 'y': funcs[model](i / 10)} for i in range(101)],
        )

    raise ValueError('Unknown computation')
