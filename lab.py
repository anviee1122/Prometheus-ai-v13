"""Bounded local scientific computations with smart input parsing, plain-English summaries, and rich plot series."""

from __future__ import annotations

import numpy as np
from scipy import integrate, optimize, stats

from smart_parse import parse_lab_json_or_friendly

EXAMPLES = {
    'statistics': ['Statistical tests', 'Welch two-sample t-test', '{"a":[1,2,3,4,5],"b":[3,4,5,6,7]}'],
    'correlation': ['Correlation analysis', 'Pearson and Spearman correlation', '{"x":[1,2,3,4,5],"y":[2,4,5,8,9]}'],
    'bootstrap': ['Uncertainty / Bootstrap', 'Bootstrap confidence interval for mean', '{"x":[1,2,3,4,5,6,7,8]}'],
    'montecarlo': ['Monte Carlo Lab', 'Estimate probability under a normal model', '{"mean":0,"sd":1,"threshold":1}'],
    'ode': ['Differential Equation Lab', 'Numerical damped harmonic oscillator', '{"damping":0.2,"frequency":2,"time":10}'],
    'classification': ['Classification Lab', 'Held-out logistic regression', '{"x":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11]],"y":[0,0,0,0,0,0,1,1,1,1,1,1]}'],
    'clustering': ['Clustering Lab', 'K-means clustering', '{"x":[[0,0],[0,1],[1,0],[8,8],[8,9],[9,8]],"k":2}'],
    'neural': ['Neural Network Lab', 'Small local MLP regression', '{"x":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9],[10],[11]],"y":[0,1,4,9,16,25,36,49,64,81,100,121]}'],
    'causal': ['Causal Adjustment Lab', 'OLS adjustment; assumes no unmeasured confounding', '{"treatment":[0,1,0,1,0,1,0,1],"outcome":[1,3,2,4,3,5,4,6],"confounders":[[1],[1],[2],[2],[3],[3],[4],[4]]}'],
    'network': ['Graph Analytics', 'Analyze supplied directed edges', '{"edges":[["AI","ML"],["ML","DL"],["AI","Logic"]]}'],
    'regression': ['Function Discovery', 'Compare linear, polynomial, exponential and logarithmic candidates', '{"x":[1,2,3,4,5,6,7,8,9,10,11,12],"y":[1,4,9,16,25,36,49,64,81,100,121,144]}'],
    'numerical': ['Numerical Optimization', 'Bounded minimization of a quadratic', '{"a":2,"b":-8,"c":3,"lower":-10,"upper":10}'],
    'anova': ['ANOVA Lab', 'One-way ANOVA', '{"groups":[[1,2,3],[3,4,5],[5,6,7]]}'],
    'pca': ['Dimensionality Reduction', 'Principal component analysis', '{"x":[[1,2],[2,4],[3,5],[4,8],[5,9]]}'],
    'bayesian': ['Bayesian Inference Lab', 'Beta-Binomial conjugate updating and 95% credible interval', '{"alpha":2,"beta":2,"successes":14,"trials":20}'],
    'timeseries': ['Time Series Anomaly Lab', 'Trend regression, rolling baseline, and z-score anomalies', '{"y":[10,11,10.5,12,11.8,24,12.5,13,13.2,13.5],"window":3}'],
    'eda': ['Exploratory Data Analysis', 'Summary quartiles, IQR outliers, skewness, kurtosis, and histogram', '{"x":[12,14,15,15,16,18,19,20,21,22,25,42],"bins":6}'],
}


def arr(v, dim=1):
    a = np.asarray(v, dtype=float)
    if a.ndim != dim or not 2 <= len(a) <= 500 or a.size > 10000 or not np.isfinite(a).all() or np.max(np.abs(a)) > 1e9:
        raise ValueError('Use bounded finite numeric arrays, 2–500 rows.')
    return a


def series(x, y):
    return [{'x': float(a), 'y': float(b)} for a, b in zip(x, y) if np.isfinite(a) and np.isfinite(b)]


def run(mode, query):
    d = parse_lab_json_or_friendly(mode, query)
    rng = np.random.default_rng(42)
    s = []
    graph = []

    if mode == 'statistics':
        a, b = arr(d['a']), arr(d['b'])
        t, p = stats.ttest_ind(a, b, equal_var=False)
        sig = 'statistically significant difference (p < 0.05)' if p < 0.05 else 'no statistically significant difference (p >= 0.05)'
        out = (
            f'Summary: Group A mean ({a.mean():.4g}) vs Group B mean ({b.mean():.4g}) shows {sig}.\n\n'
            f'Welch t={t:.6g}; p={p:.6g}. Assumes independent observations.'
        )
        s = series([1, 2], [a.mean(), b.mean()])

    elif mode == 'correlation':
        x, y = arr(d['x']), arr(d['y'])
        pr = stats.pearsonr(x, y).statistic
        sr = stats.spearmanr(x, y).statistic
        strength = 'strong' if abs(pr) >= 0.7 else ('moderate' if abs(pr) >= 0.4 else 'weak')
        direction = 'positive' if pr >= 0 else 'negative'
        out = (
            f'Summary: There is a {strength} {direction} relationship between x and y (r={pr:.4g}).\n\n'
            f'Pearson r={pr:.6g}; Spearman rho={sr:.6g}. Correlation is not causation.'
        )
        s = series(x, y)

    elif mode == 'bootstrap':
        x = arr(d['x'])
        means = rng.choice(x, (2000, len(x)), replace=True).mean(axis=1)
        lo, hi = np.quantile(means, [.025, .975])
        out = (
            f'Summary: The average is {x.mean():.4g}, and 95% of resampled averages fall between {lo:.4g} and {hi:.4g}.\n\n'
            f'Mean={x.mean():.6g}; 95% percentile bootstrap interval [{lo:.6g}, {hi:.6g}]. Assumes representative IID observations.'
        )
        counts, edges = np.histogram(means, bins=16)
        centers = 0.5 * (edges[:-1] + edges[1:])
        s = series(centers, counts)

    elif mode == 'montecarlo':
        m, sd, t = map(float, (d['mean'], d['sd'], d['threshold']))
        assert np.isfinite([m, sd, t]).all() and 0 < sd <= 1e9
        x = rng.normal(m, sd, 10000)
        p = np.mean(x > t)
        se = np.sqrt(p * (1 - p) / len(x))
        out = (
            f'Summary: Out of 10,000 simulated trials (mean={m:g}, sd={sd:g}), about {p * 100:.2f}% exceeded {t:g}.\n\n'
            f'P(X > threshold) ≈ {p:.6g}; Monte Carlo standard error {se:.6g}. Model-based estimate.'
        )
        grid = np.linspace(m - 3.5 * sd, m + 3.5 * sd, 81)
        s = series(grid, stats.norm.pdf(grid, m, sd))

    elif mode == 'ode':
        c, w, t = map(float, (d['damping'], d['frequency'], d['time']))
        assert 0 <= c <= 20 and 0 < w <= 20 and 0 < t <= 100
        sol = integrate.solve_ivp(
            lambda t, z: [z[1], -c * z[1] - w * w * z[0]],
            (0, t),
            [1, 0],
            t_eval=np.linspace(0, t, 201),
            rtol=1e-7,
            atol=1e-9,
        )
        out = (
            f'Summary: Simulated damped oscillation over {t:g}s (final displacement {sol.y[0][-1]:.4g}).\n\n'
            f'Damped oscillator: {sol.message}'
        )
        s = series(sol.t, sol.y[0])

    elif mode in ('classification', 'neural'):
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, mean_squared_error
        from sklearn.model_selection import train_test_split
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        import warnings

        x, y = arr(d['x'], 2), arr(d['y'])
        assert len(x) >= 12 and len(x) == len(y)
        a, b, c, e = train_test_split(
            x, y, test_size=.33, random_state=42, stratify=y if mode == 'classification' else None
        )
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500)
            if mode == 'classification'
            else TransformedTargetRegressor(
                regressor=MLPRegressor(hidden_layer_sizes=(32, 16), solver='lbfgs', max_iter=1500, random_state=42),
                transformer=StandardScaler(),
            ),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(a, c)
        p = model.predict(b)
        if mode == 'classification':
            acc = accuracy_score(e, p)
            out = (
                f'Summary: Logistic regression correctly classified {acc * 100:.1f}% of held-out test samples.\n\n'
                f'Held-out accuracy: {acc}; small sample results are unstable.'
            )
        else:
            mse = mean_squared_error(e, p)
            warn_flag = 'yes' if any(issubclass(w.category, ConvergenceWarning) for w in caught) else 'none reported'
            out = (
                f'Summary: Local neural MLP achieved held-out MSE of {mse:.4g} across {len(b)} test samples.\n\n'
                f'Held-out MSE: {mse}; small sample results are unstable. Convergence warning: {warn_flag}.'
            )
        s = series(range(len(p)), p)

    elif mode == 'clustering':
        from sklearn.cluster import KMeans

        x = arr(d['x'], 2)
        k = int(d['k'])
        assert 2 <= k <= min(10, len(x))
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        counts = {int(c_id): int((m.labels_ == c_id).sum()) for c_id in range(k)}
        out = (
            f'Summary: Grouped {len(x)} points into {k} clusters (sizes: {counts}).\n\n'
            f'Labels: {m.labels_.tolist()}\nInertia: {m.inertia_:.6g}'
        )
        if x.shape[1] >= 2:
            s = series(x[:, 0], x[:, 1])
        else:
            s = series(range(len(x)), m.labels_)

    elif mode == 'causal':
        import statsmodels.api as sm

        t, y, c = arr(d['treatment']), arr(d['outcome']), arr(d['confounders'], 2)
        X = sm.add_constant(np.column_stack([t, c]), has_constant='add')
        assert len(y) > X.shape[1] and np.linalg.matrix_rank(X) == X.shape[1]
        m = sm.OLS(y, X).fit()
        coef = float(m.params[1])
        out = (
            f'Summary: After adjusting for confounders, treatment shifts the outcome by {coef:+.4g} units.\n\n'
            f'Adjusted treatment coefficient: {coef:.6g}. Causal interpretation requires correct adjustment set, '
            f'positivity and no unmeasured confounding; not established by this calculation.'
        )
        s = series(range(len(y)), y)

    elif mode == 'network':
        import networkx as nx

        edges = d['edges']
        assert 1 <= len(edges) <= 100 and all(
            len(e) == 2 and all(isinstance(v, str) and len(v) <= 100 for v in e) for e in edges
        )
        g = nx.DiGraph(edges)
        pr = nx.pagerank(g)
        top_node = max(pr, key=pr.get)
        is_dag = nx.is_directed_acyclic_graph(g)
        out = (
            f'Summary: Graph has {len(g)} nodes and {g.number_of_edges()} directed edges '
            f'({"acyclic / no loops" if is_dag else "contains cycles"}). Highest PageRank: {top_node} ({pr[top_node]:.3f}).\n\n'
            f'Nodes: {len(g)}; edges: {g.number_of_edges()}; DAG: {is_dag}\nPageRank: {pr}'
        )
        graph = [dict(source=a, target=b, relation='supplied edge') for a, b in list(g.edges)[:30]]

    elif mode == 'regression':
        x, y = arr(d['x']), arr(d['y'])
        assert len(x) >= 12 and len(x) == len(y)
        idx = rng.permutation(len(x))
        a, b = idx[:int(.7 * len(x))], idx[int(.7 * len(x)):]
        candidates = []
        for name, f in [
            ('linear', lambda x: np.column_stack([np.ones(len(x)), x])),
            ('quadratic', lambda x: np.column_stack([np.ones(len(x)), x, x * x])),
            ('logarithmic', lambda x: np.column_stack([np.ones(len(x)), np.log(x)])),
            ('cubic', lambda x: np.column_stack([np.ones(len(x)), x, x * x, x * x * x])),
        ]:
            with np.errstate(all='ignore'):
                z = f(x)
            if not np.isfinite(z).all():
                continue
            coef = np.linalg.lstsq(z[a], y[a], rcond=None)[0]
            pred = z @ coef
            mse = np.mean((pred[b] - y[b]) ** 2)
            candidates.append((mse, name, coef, pred))

        if np.all(y[a] > 0) or np.all(y[a] < 0):
            sign = float(np.sign(y[a][0]))
            center = float(np.mean(x[a]))
            scale = float(np.std(x[a]))
            if scale > 0:
                z = (x - center) / scale
                slope, intercept = np.polyfit(z[a], np.log(np.abs(y[a])), 1)
                with np.errstate(over='ignore', invalid='ignore'):
                    pred = sign * np.exp(intercept + slope * z)
                    mse = float(np.mean((pred[b] - y[b]) ** 2))
                if np.isfinite(pred).all() and np.isfinite(mse):
                    candidates.append(
                        (mse, 'exponential (sign * exp(intercept + rate * (x-center)/scale))', np.array([sign, intercept, slope, center, scale]), pred)
                    )
        mse, name, coef, pred = min(candidates, key=lambda v: v[0])
        out = (
            f'Summary: Best mathematical fit is "{name}" with validation MSE {mse:.4g}.\n\n'
            f'Best candidate: {name}; validation MSE {mse:.6g}; coefficients {coef.tolist()}. Fixed function library, not unrestricted symbolic regression.'
        )
        order = np.argsort(x)
        s = series(x[order], pred[order])

    elif mode == 'numerical':
        a, b, c, l, u = map(float, (d['a'], d['b'], d['c'], d['lower'], d['upper']))
        assert np.isfinite([a, b, c, l, u]).all() and l < u and a > 0
        f = lambda x: a * x * x + b * x + c
        r = optimize.minimize_scalar(f, bounds=(l, u), method='bounded')
        out = (
            f'Summary: Lowest point on [{l:g}, {u:g}] is at x = {r.x:.4g}, where f(x) = {r.fun:.4g}.\n\n'
            f'Minimum x={r.x:.6g}; objective={r.fun:.6g}'
        )
        x = np.linspace(l, u, 101)
        s = series(x, f(x))

    elif mode == 'anova':
        groups = [arr(v) for v in d['groups']]
        assert 2 <= len(groups) <= 10
        f, p = stats.f_oneway(*groups)
        sig = 'statistically significant difference across groups (p < 0.05)' if p < 0.05 else 'no significant difference across groups (p >= 0.05)'
        out = (
            f'Summary: Comparing {len(groups)} groups shows {sig}.\n\n'
            f'F={f:.6g}; p={p:.6g}. Assumes independent observations and equal variances.'
        )
        s = series(range(1, len(groups) + 1), [g.mean() for g in groups])

    elif mode == 'pca':
        from sklearn.decomposition import PCA

        x = arr(d['x'], 2)
        m = PCA(n_components=min(2, *x.shape)).fit(x)
        ratios = m.explained_variance_ratio_.tolist()
        out = (
            f'Summary: Top component captures {ratios[0] * 100:.1f}% of total data variance.\n\n'
            f'Explained variance ratios: {ratios}'
        )
        s = series(range(1, len(ratios) + 1), ratios)

    elif mode == 'bayesian':
        a0, b0 = float(d['alpha']), float(d['beta'])
        succ, trials = int(d['successes']), int(d['trials'])
        assert np.isfinite([a0, b0]).all() and 0 < a0 <= 1000 and 0 < b0 <= 1000 and 0 <= succ <= trials <= 100000 and trials >= 1
        a1, b1 = a0 + succ, b0 + (trials - succ)
        mean = a1 / (a1 + b1)
        lo, hi = stats.beta.ppf([0.025, 0.975], a1, b1)
        mode_val = (a1 - 1) / (a1 + b1 - 2) if a1 > 1 and b1 > 1 else mean
        grid = np.linspace(0.005, 0.995, 101)
        pdf = stats.beta.pdf(grid, a1, b1)
        out = (
            f'Summary: After {succ}/{trials} successes, the estimated probability is {mean * 100:.1f}% (95% range: {lo * 100:.1f}%–{hi * 100:.1f}%).\n\n'
            f'Posterior Beta({a1:.4g}, {b1:.4g})\n\nPosterior mean: {mean:.6g}\nPosterior MAP: {mode_val:.6g}\n'
            f'95% credible interval: [{lo:.6g}, {hi:.6g}]\nPrior: Beta({a0:.4g}, {b0:.4g}); observed {succ}/{trials} successes.'
        )
        s = series(grid, pdf)

    elif mode == 'timeseries':
        y = arr(d['y'])
        w = int(d.get('window', 3))
        assert 2 <= w <= min(20, len(y))
        idx = np.arange(len(y), dtype=float)
        reg = stats.linregress(idx, y)
        trend = reg.intercept + reg.slope * idx
        resid = y - trend
        sd = float(np.std(resid))
        z = (resid / sd) if sd > 0 else np.zeros_like(resid)
        anomalies = [int(i) for i in np.where(np.abs(z) > 2.0)[0]]
        roll = np.convolve(y, np.ones(w) / w, mode='valid')
        anom_msg = f'spike(s) at index {anomalies}' if anomalies else 'no sharp spikes'
        out = (
            f'Summary: Series of {len(y)} points shows {anom_msg} (slope {reg.slope:+.4g}/step).\n\n'
            f'Observations: {len(y)} | Rolling window: {w}\n\nLinear trend slope: {reg.slope:.6g} (p={reg.pvalue:.6g})\n'
            f'Residual std: {sd:.6g}\nLatest rolling mean: {roll[-1]:.6g}\nDetected anomalies (|z| > 2): {anomalies or "none"}'
        )
        s = series(idx, y)

    elif mode == 'eda':
        x = arr(d['x'])
        bins = int(d.get('bins', 8))
        assert 2 <= bins <= 30
        q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
        iqr = q3 - q1
        outliers = [float(v) for v in x if v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr]
        counts, edges = np.histogram(x, bins=bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        skew = float(stats.skew(x)) if len(x) >= 3 else 0.0
        kurt = float(stats.kurtosis(x)) if len(x) >= 4 else 0.0
        out = (
            f'Summary: {len(x)} values centered at median {med:.4g} (mean {x.mean():.4g}), '
            f'with {len(outliers)} IQR outlier(s).\n\n'
            f'Count: {len(x)} | Mean: {x.mean():.6g} | Std: {x.std(ddof=1):.6g}\n\n'
            f'Min: {x.min():.6g} | Q1: {q1:.6g} | Median: {med:.6g} | Q3: {q3:.6g} | Max: {x.max():.6g}\n'
            f'IQR: {iqr:.6g} | Skewness: {skew:.6g} | Excess kurtosis: {kurt:.6g}\nIQR outliers: {outliers or "none"}'
        )
        s = series(centers, counts)

    else:
        raise ValueError('Unknown lab mode')

    return out, s, graph
