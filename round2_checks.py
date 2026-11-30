"""
Checks.

  A. Joint versus sequential selection of (beta, lambda)
     Sequential (paper): beta chosen for the local models, then lambda with
     beta fixed. Joint: (beta, lambda) chosen together on the same inner
     folds by the network-wide validation error over the full grid.
  B. Solver tolerance                                
     For every graph, origin, country set and specification, the federated
     solution at the paper's tolerance (1e-6) and at 1e-8 and 1e-10 is
     compared with the exact GTVMin solution, in parameters and in TWh.

Writes results_revised/round2_*.csv and prints a summary.
"""

import numpy as np
import pandas as pd

import gtvmin_fl_revised as g
from revised_statistics import block_bootstrap_gm, cluster_mean_test

DATA = 'owid-energy-data.csv'
OUT = 'results_revised'
N_VAL, MIN_FIT = 5, 6
GRAPH_KINDS = ['similarity', 'similarity_fullhistory', 'complete_similarity',
               'complete_equal', 'geographic', 'param_knn']
TOLS = [1e-6, 1e-8, 1e-10]
SEED = 20261126


def origin_data(panel, spec, t0):
    train, test = {}, {}
    for n in panel.countries:
        d = panel.designs[spec][n]
        tr = d[d['year'] <= t0]
        train[n] = (tr[g.FEATURES].values, tr['y'].values, tr['year'].values)
        test[n] = d[d['year'] == t0 + 1].iloc[0]
    return train, test


def forecasts_twh(spec, nodes, train, test, Theta):
    out = {}
    for i, n in enumerate(nodes):
        tf = g.LocalTransform(spec).fit(train[n][0], train[n][1])
        x = tf.tx(test[n][g.FEATURES].values.reshape(1, -1).astype(float))
        out[n] = float(g.to_twh(spec, tf.inv(g.predict_linear(Theta[i], x))[0],
                                test[n]['E_prev']))
    return out


def graph_W(kind, panel, nodes, spec, train, betas, t0):
    theta_loc = None
    if kind == 'param_knn':
        A, c, _, _ = g.node_systems(train, spec, betas, nodes)
        theta_loc = np.linalg.solve(A, c[..., None])[..., 0]
    means = panel.profile_means(None if kind == 'similarity_fullhistory' else t0)
    G = g.build_graph(kind, nodes, means=means, thetas=theta_loc)
    return g.weight_matrix(G, nodes)


def joint_selection_errors(train, spec, nodes, W):
    """Network-wide inner-validation SSE for every (beta, lambda) pair."""
    years = train[nodes[0]][2]
    E = np.zeros((len(g.BETA_GRID), len(g.LAMBDA_GRID)))
    for mask in g.inner_splits(years, N_VAL, MIN_FIT):
        for a, b in enumerate(g.BETA_GRID):
            A, c, const, val = g.node_systems(train, spec, {n: b for n in nodes},
                                              nodes, mask)
            for k, lam in enumerate(g.LAMBDA_GRID):
                Th = g.GTVMin(A, c, const, W, lam).exact()
                E[a, k] += sum(((g.predict_linear(Th[i], Xv) - yv) ** 2).sum()
                               for i, (Xv, yv) in enumerate(val))
    return E


def gm_rel(df, a, b):
    r = df.groupby('Country').apply(
        lambda d: np.mean((d['Actual'] - d[a]) ** 2) / np.mean((d['Actual'] - d[b]) ** 2))
    return float(np.exp(np.log(r).mean())), int((r < 1).sum())


def main():
    rng = np.random.default_rng(SEED)
    joint_rows, tol_rows, pred_rows = [], [], []

    def add_pred(cset, spec, n, year, method, value):
        pred_rows.append({'CountrySet': cset, 'Spec': spec, 'Country': n,
                          'Year': year, 'Method': method, 'Predicted': value})

    for cset in ('europe', 'paper18'):
        panel = g.EnergyPanel(DATA, g.COUNTRY_SETS[cset])
        nodes = panel.countries
        for spec in ('levels', 'growth'):
            for t0 in range(panel.first_target_year + 9, panel.last_year):
                print(f'  {cset} {spec} origin {t0}')
                train, test = origin_data(panel, spec, t0)
                b_seq = g.tune_beta_network(train, nodes, spec, g.BETA_GRID, N_VAL, MIN_FIT)
                betas = {n: b_seq for n in nodes}
                A, c, const, _ = g.node_systems(train, spec, betas, nodes)
                theta_loc = np.linalg.solve(A, c[..., None])[..., 0]

                for kind in GRAPH_KINDS:
                    W = graph_W(kind, panel, nodes, spec, train, betas, t0)
                    lam, _ = g.tune_lambda(train, spec, betas, nodes, W,
                                           g.LAMBDA_GRID, N_VAL, MIN_FIT)
                    solver = g.GTVMin(A, c, const, W, lam)
                    star = solver.exact()
                    f_star = forecasts_twh(spec, nodes, train, test, star)

                    # B. tolerance
                    for tol in TOLS:
                        Th, info = solver.federated(Theta0=theta_loc, tol=tol,
                                                    max_iter=2_000_000)
                        f_t = forecasts_twh(spec, nodes, train, test, Th)
                        dtwh = np.array([abs(f_t[n] - f_star[n]) for n in nodes])
                        tol_rows.append({
                            'CountrySet': cset, 'Spec': spec, 'Graph': kind,
                            'Origin': t0, 'Lambda': lam, 'Tol': tol,
                            'Iterations': info['iterations'],
                            'Converged': info['converged'],
                            'MaxParamDevFromExact': float(np.abs(Th - star).max()),
                            'MaxForecastDiffTWh': dtwh.max(),
                            'MaxForecastDiffRel': max(dtwh[i] / f_star[n]
                                                      for i, n in enumerate(nodes))})
                        if kind == 'similarity':
                            for n in nodes:
                                add_pred(cset, spec, n, t0 + 1, f'FL_tol{tol:g}', f_t[n])
                    if kind != 'similarity':
                        continue
                    for n in nodes:
                        add_pred(cset, spec, n, t0 + 1, 'FL_exact', f_star[n])
                        add_pred(cset, spec, n, t0 + 1, 'Persistence', test[n]['E_prev'])
                        add_pred(cset, spec, n, t0 + 1, 'Actual', test[n]['E'])

                    # A. joint selection on the same graph
                    E = joint_selection_errors(train, spec, nodes, W)
                    a, k = np.unravel_index(np.argmin(E), E.shape)
                    b_j, lam_j = g.BETA_GRID[a], g.LAMBDA_GRID[k]
                    Aj, cj, kj, _ = g.node_systems(train, spec, {n: b_j for n in nodes}, nodes)
                    f_j = forecasts_twh(spec, nodes, train, test,
                                        g.GTVMin(Aj, cj, kj, W, lam_j).exact())
                    seq_err = E[g.BETA_GRID.index(b_seq), g.LAMBDA_GRID.index(lam)]
                    joint_rows.append({
                        'CountrySet': cset, 'Spec': spec, 'Origin': t0,
                        'Beta_seq': b_seq, 'Lambda_seq': lam,
                        'Beta_joint': b_j, 'Lambda_joint': lam_j,
                        'Same': (b_j == b_seq) and (lam_j == lam),
                        'InnerSSE_seq': seq_err, 'InnerSSE_joint': E[a, k],
                        'InnerSSE_reduction': 1 - E[a, k] / seq_err})
                    for n in nodes:
                        add_pred(cset, spec, n, t0 + 1, 'FL_joint', f_j[n])

    joint = pd.DataFrame(joint_rows)
    tol = pd.DataFrame(tol_rows)
    preds = (pd.DataFrame(pred_rows)
             .pivot_table(index=['CountrySet', 'Spec', 'Country', 'Year'],
                          columns='Method', values='Predicted').reset_index())
    joint.to_csv(f'{OUT}/round2_joint_selection.csv', index=False)
    tol.to_csv(f'{OUT}/round2_tolerance.csv', index=False)
    preds.to_csv(f'{OUT}/round2_predictions.csv', index=False)

    acc = []
    main_preds = pd.read_csv(f'{OUT}/predictions.csv')
    for (cset, spec), d in preds.groupby(['CountrySet', 'Spec']):
        mp = main_preds.query('CountrySet == @cset and Spec == @spec')
        fl_main = mp[mp['Method'] == 'FL_similarity'].set_index(['Country', 'Year'])['Predicted']
        d = d.set_index(['Country', 'Year'])
        d['FL_main'] = fl_main
        d = d.reset_index()
        assert np.allclose(d['FL_main'], d['FL_tol1e-06']), 'FL rerun differs from main run'
        row = {'CountrySet': cset, 'Spec': spec}
        for m in ['FL_main', 'FL_tol1e-08', 'FL_tol1e-10', 'FL_exact', 'FL_joint']:
            row[f'GM_{m}'], row[f'Beat_{m}'] = gm_rel(d, m, 'Persistence')
        j = pd.DataFrame({'Country': d['Country'], 'Year': d['Year'],
                          'e_a': d['Actual'] - d['FL_joint'],
                          'e_b': d['Actual'] - d['FL_main']})
        t = cluster_mean_test(j)
        gm, lo, hi = block_bootstrap_gm(j, rng)
        row.update({'Joint_vs_Seq_MeanRelDiff': t['MeanRelDiff'],
                    'Joint_vs_Seq_p': t['p_diff'],
                    'Joint_vs_Seq_GM': gm, 'Joint_vs_Seq_GM_lo': lo,
                    'Joint_vs_Seq_GM_hi': hi})
        acc.append(row)
    acc = pd.DataFrame(acc)
    acc.to_csv(f'{OUT}/round2_accuracy_summary.csv', index=False)

    pd.set_option('display.width', 250)
    print('\n=== A. joint vs sequential selection ===')
    print(joint.groupby(['CountrySet', 'Spec']).agg(
        same=('Same', 'sum'), n=('Same', 'size'),
        med_sse_red=('InnerSSE_reduction', 'median')).to_string())
    print(acc.T.to_string())
    print('\n=== B. tolerance ===')
    print(tol[tol['Tol'] == 1e-6].sort_values('MaxParamDevFromExact', ascending=False)
          .head(5).to_string(index=False))
    print(tol.groupby('Tol')[['MaxParamDevFromExact', 'MaxForecastDiffTWh',
                              'MaxForecastDiffRel', 'Iterations']].max().to_string())


if __name__ == '__main__':
    main()
