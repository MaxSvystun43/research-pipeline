"""Лабораторна 5: статистичний аналіз experiment_data.csv і побудова трьох PNG.
Читає data/experiment_data.csv, зберігає графіки в results/."""

import matplotlib
matplotlib.use("Agg")   # малюємо у файли, без вікон


print("\n=== 1. Завантаження та дослідження даних ===")

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
sns.set_theme(style='whitegrid'); pd.set_option('display.precision', 3); pd.set_option('display.width', 200); pd.set_option('display.max_columns', None)

df = pd.read_csv('data/experiment_data.csv')
print(df.head()); df.info()

print('Пропущені:', df.isnull().sum().sum(), '| дублікати:', df.duplicated().sum())
for col in ['e_beta', 'dA']:
    q1, q3 = df[col].quantile([.25, .75]); iqr = q3 - q1
    print(f"{col}: {((df[col] < q1 - 1.5*iqr) | (df[col] > q3 + 1.5*iqr)).sum()} викидів за правилом 1.5·IQR")


print("\n=== 2. Описовий аналіз ===")

desc = df[['e_beta', 'dA']].agg(['mean', 'median', 'std', 'min', 'max']).T
desc['IQR'] = [df[c].quantile(.75) - df[c].quantile(.25) for c in desc.index]
print(desc)

print(df.groupby(['sigma', 'scheme'])['dA'].agg(N='count', Mean='mean', Median='median', SD='std'))

wide = df.pivot(index=['sigma', 'pair_id'], columns='scheme', values='dA').reset_index()
wide['D'] = wide['Ц'] - wide['ЦП']
print(wide.groupby('sigma')['D'].agg(N='count', Mean='mean', SD='std', zeros=lambda d: (d == 0).sum()))

plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x='sigma', y='dA', hue='scheme', showmeans=True)
plt.xlabel('Рівень шуму σ'); plt.ylabel('Втрата ΔA, % від A*'); plt.title('Втрата ΔA за схемами вимірювань'); plt.legend(title='Схема')
plt.tight_layout(); plt.savefig('results/fig1_boxplot.png', dpi=200); plt.close("all")

g = sns.displot(data=wide, x='D', col='sigma', bins=15, height=3, aspect=1.1)
g.set_axis_labels('D = ΔA(Ц) − ΔA(ЦП), %', 'Кількість пар'); g.set_titles('σ = {col_name}')
g.savefig('results/fig2_hist_D.png', dpi=200); plt.close("all")

plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x='e_beta', y='dA', hue='scheme', style='scheme', alpha=.7)
plt.xlabel('Відносна похибка оцінки Eβ'); plt.ylabel('Втрата ΔA, % від A*'); plt.title('Втрата ΔA залежно від похибки оцінки β'); plt.legend(title='Схема')
plt.tight_layout(); plt.savefig('results/fig3_scatter.png', dpi=200); plt.close("all")


print("\n=== 3. Перевірка припущень ===")

for s, g in wide.groupby('sigma'):
    w, p = stats.shapiro(g['D']); print(f"sigma={s}: Shapiro-Wilk W={w:.3f}, p={p:.2g}")
groups = [g['dA'].values for _, g in df.groupby(['sigma', 'scheme'])]
print("Levene:   W=%.3f, p=%.2g" % stats.levene(*groups))
print("Bartlett: T=%.3f, p=%.2g" % stats.bartlett(*groups))


print("\n=== 4. Тестування гіпотез, effect size, довірчі інтервали ===")

rng = np.random.default_rng(2026); res = []
for s, g in wide.groupby('sigma'):
    d = g['D'].values; nz = d[d != 0]
    w = stats.wilcoxon(nz)                                   # нульові різниці відкидаються
    r = stats.rankdata(np.abs(nz)); rrb = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()   # рангово-бісеріальна кореляція
    t = stats.ttest_rel(g['Ц'], g['ЦП'])
    boot = rng.choice(d, (10000, len(d))).mean(axis=1)       # bootstrap-ДІ для середнього D
    res.append(dict(sigma=s, n_nonzero=len(nz), W=w.statistic, p=w.pvalue, r_rb=rrb, mean_D=d.mean(),
                    d_z=d.mean()/d.std(ddof=1), CI_low=np.percentile(boot, 2.5), CI_high=np.percentile(boot, 97.5),
                    t=t.statistic, p_t=t.pvalue))
res = pd.DataFrame(res); print(res)


print("\n=== 5. Корекція множинних порівнянь (3 тести) ===")

res['p_bonf'] = multipletests(res['p'], method='bonferroni')[1]
res['p_holm'] = multipletests(res['p'], method='holm')[1]
res['p_fdr'] = multipletests(res['p'], method='fdr_bh')[1]
res['значущий (Holm)'] = res['p_holm'] < 0.05
print(res[['sigma', 'p', 'p_bonf', 'p_holm', 'p_fdr', 'значущий (Holm)']])

print((wide.assign(same=wide['D'] == 0).groupby('sigma')['same'].mean()*100).round(0))
print(df.groupby(['sigma', 'scheme'])['e_beta'].mean().unstack().round(4))


print("\nГотово: results/fig1..fig3 (PNG)")
