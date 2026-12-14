# セル9：他者予測あり／なしを、シードごとに並べる（セル2を実行してから。セル5〜8は不要）
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib            # 日本語フォント（入っていなければセル「（任意）」を先に実行）
except ImportError:
    pass

COST_TAG = '' if MOVE_COST == 0.02 else f'_c{round(MOVE_COST * 100):03d}'
DIRS = {'あり': f'{BASE}/eval{COST_TAG}', 'なし': f'{BASE}/eval{COST_TAG}_nop'}
PAIRS = ['wmFocal_x_wm', 'wmFocal_x_random', 'rndFocal_x_random', 'rndFocal_x_wm']
SHORT = {'wmFocal_x_wm': 'WM育ち×WM', 'wmFocal_x_random': 'WM育ち×ランダム（入替）',
         'rndFocal_x_random': 'ランダム育ち×ランダム', 'rndFocal_x_wm': 'ランダム育ち×WM（入替）'}
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}   # t分布の97.5%点（自由度→値）

# --- シードごとの値（100ブロック×5試行の平均） ---
recs = []
for op, d in DIRS.items():
    for path in glob.glob(f'{d}/*.json'):
        pair, seed = os.path.basename(path)[:-5].rsplit('_s', 1)
        r = pd.DataFrame(json.load(open(path))['rows'])
        stop = 1 - r['moves_post0'].sum() / r['steps_after_clear'].sum() if r['steps_after_clear'].sum() > 0 else np.nan
        recs.append({'他者予測': op, 'pair': pair, 'seed': int(seed),
                     '完了歩数': r['clear_time'].mean(), '回収本数': r['collected'].mean(),
                     '取り残し（相方側）': r['left_partner_side'].mean(), '相方側で取った本数': r['focal_on_partner_side'].mean(),
                     '無駄足': r['waste0'].mean(), '止まる割合': stop})
S = pd.DataFrame(recs)
METRICS = ['完了歩数', '回収本数', '取り残し（相方側）', '相方側で取った本数', '無駄足', '止まる割合']

def summarize(x):
    x = x.dropna(); n = len(x)
    if n == 0: return pd.Series({'平均': np.nan, 'SD': np.nan, '最小': np.nan, '最大': np.nan, '95%CI±': np.nan, 'n': 0})
    sd = x.std(ddof=1) if n > 1 else np.nan
    return pd.Series({'平均': x.mean(), 'SD': sd, '最小': x.min(), '最大': x.max(),
                      '95%CI±': T95.get(n - 1, 1.96) * sd / np.sqrt(n) if n > 1 else np.nan, 'n': n})

# 表1：シードごとの生の値
print('表1　シードごとの値（行＝ペア×シード、列＝指標×他者予測）')
t1 = S.pivot_table(index=['pair', 'seed'], columns='他者予測', values=METRICS).reindex(PAIRS, level=0)
t1 = t1.reindex(columns=pd.MultiIndex.from_product([METRICS, ['あり', 'なし']])).rename(index=SHORT, level=0)
display(t1.round(2))

# 表2：シード間のばらつき（平均・SD・最小〜最大・95%信頼区間の幅）
print('表2　シード間のばらつき（95%CI± は t分布。シード3つなので幅は広く出る）')
t2 = S.groupby(['pair', '他者予測'])[['完了歩数', '回収本数']].apply(
        lambda g: pd.concat({m: summarize(g[m]) for m in ['完了歩数', '回収本数']}))
t2 = t2.reindex(PAIRS, level=0).rename(index=SHORT, level=0)
display(t2.round(2))

# 表3：入れ替えの損失（同じシードの中で引き算してから、シード間でまとめる）
W = S.pivot_table(index=['他者予測', 'seed'], columns='pair', values='完了歩数')
cost = pd.DataFrame({
    '損失A（WM育ち×ランダム − ランダム育ち×ランダム）': W['wmFocal_x_random'] - W['rndFocal_x_random'],
    '損失B（WM育ち×ランダム − WM育ち×WM）': W['wmFocal_x_random'] - W['wmFocal_x_wm'],
    '利得C（ランダム育ち×WM − ランダム育ち×ランダム）': W['rndFocal_x_wm'] - W['rndFocal_x_random'],
})
print('表3a　入れ替えによる完了歩数の差（シードごと。正＝遅くなる）')
display(cost.round(2))
print('表3b　その差のシード間まとめ')
display(cost.groupby(level='他者予測').apply(lambda g: g.apply(summarize)).round(2))

# 表4：あり − なし（同じシード番号どうしの対応のある差）
both = cost.unstack('他者予測')
diff = pd.DataFrame({c: both[(c, 'あり')] - both[(c, 'なし')] for c in cost.columns}).dropna()
print('表4　他者予測あり − なし（同じシード番号どうし）。0をまたぐなら「差があるとは言えない」')
display(pd.concat([diff.round(2), diff.apply(summarize).round(2)]))

# --- 図：シードごとの点と、あり→なしをつなぐ線 ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, m in zip(axes[:2], ['完了歩数', '回収本数']):
    for i, pair in enumerate(PAIRS):
        for seed, g in S[S.pair == pair].groupby('seed'):
            g = g.set_index('他者予測').reindex(['あり', 'なし'])
            ax.plot([i - 0.15, i + 0.15], g[m].values, '-o', color=f'C{seed}', alpha=0.8,
                    label=f'シード{seed}' if i == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[p] for p in PAIRS], rotation=15, fontsize=8)
    ax.set_title(f'{m}（各ペアの左＝あり、右＝なし）')
axes[0].legend(fontsize=8)
ax = axes[2]
for j, c in enumerate(cost.columns[:2]):
    for k, op in enumerate(['あり', 'なし']):
        v = cost.xs(op, level='他者予測')[c]
        x = j * 3 + k
        ax.scatter([x] * len(v), v, color=[f'C{s}' for s in v.index], zorder=3)
        ax.errorbar(x, v.mean(), yerr=summarize(v)['95%CI±'], fmt='_', color='k', capsize=6, ms=20)
ax.axhline(0, color='gray', lw=0.8)
ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(['損失A\nあり', '損失A\nなし', '損失B\nあり', '損失B\nなし'])
ax.set_title('入れ替えの損失（点＝シード、黒＝平均±95%CI）')
plt.tight_layout(); plt.show()
