# セル10（コスト0.1版）：シードをまたいだ組み合わせ（学習なし・評価だけ）。セル1〜3を実行してから。
# シードiで育った世界モデル（エージェント0）を、シードjで育った世界モデル（エージェント1）と組ませる。
# 同じシードどうし（i=j）より、別のシードどうし（i≠j）が遅ければ「シードごとに別の取り決め＝慣習」。
import itertools, json, os, subprocess, time
import numpy as np
import pandas as pd
try:
    import japanize_matplotlib
except ImportError:
    pass
import matplotlib.pyplot as plt

COST = 0.1                                    # Study 2（移動コスト0.1）
RUNDIRS = {'あり': f'{BASE}/runs_c010'}       # コスト0.1は予測ありだけ
SEEDS = [0, 1, 2]
EVAL_SEED = 123                               # 9通りすべて同じ薪の配置で比べる
EVAL_BLOCKS = 100
MAX_PARALLEL = 4
OUT = f'{BASE}/eval_cross_c010'
os.makedirs(OUT, exist_ok=True)

# --- 評価を回す（終わったものは飛ばす） ---
jobs = []
for op, rd in RUNDIRS.items():
    tag = 'on' if op == 'あり' else 'off'
    for i, j in itertools.product(SEEDS, SEEDS):
        fo, pa = f'{rd}/wm_s{i}', f'{rd}/wm_s{j}'
        out = f'{OUT}/{tag}_f{i}_p{j}.json'
        if os.path.exists(out):
            continue
        if not (os.path.exists(f'{fo}/done.txt') and os.path.exists(f'{pa}/done.txt')):
            print(f'学習が終わっていないので飛ばします: {fo} / {pa}'); continue
        jobs.append(['python', '-u', SCRIPT, '--mode', 'eval', '--focal', f'{fo}:0', '--partner_spec', f'{pa}:1',
                     '--seed', str(EVAL_SEED), '--eval_blocks', str(EVAL_BLOCKS), '--move_cost', str(COST), '--out', out])
print(f'回す評価: {len(jobs)} 本')
running, t0 = [], time.time()
while jobs or running:
    while jobs and len(running) < MAX_PARALLEL:
        running.append(subprocess.Popen(jobs.pop(0), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    time.sleep(5)
    for p in [p for p in running if p.poll() is not None]:
        if p.returncode != 0:
            print('エラー:', p.stderr.read().decode()[-500:])
        running.remove(p)
    print(f'\r経過 {int(time.time() - t0)} 秒 / 残り {len(jobs) + len(running)} 本', end='')
print('\n評価が終わりました')

# --- 集計 ---
recs = []
for op in RUNDIRS:
    tag = 'on' if op == 'あり' else 'off'
    for i, j in itertools.product(SEEDS, SEEDS):
        path = f'{OUT}/{tag}_f{i}_p{j}.json'
        if not os.path.exists(path):
            continue
        r = pd.DataFrame(json.load(open(path))['rows'])
        recs.append({'他者予測': op, 'focal': i, 'partner': j, '同じシード': i == j,
                     '完了歩数': r['clear_time'].mean(), '回収本数': r['collected'].mean(),
                     '相方側で取った本数': r['focal_on_partner_side'].mean(), '無駄足': r['waste0'].mean()})
X = pd.DataFrame(recs)

for op in RUNDIRS:
    g = X[X['他者予測'] == op]
    if g.empty: continue
    print(f'\n表A（他者予測{op}）　完了歩数：行＝自分のシード、列＝相方のシード（対角が同じシード）')
    display(g.pivot(index='focal', columns='partner', values='完了歩数').round(2))
    print(f'表A\'（他者予測{op}）　回収本数')
    display(g.pivot(index='focal', columns='partner', values='回収本数').round(2))

# 自分のシードごとに「別シードの相方との平均 − 同じシードの相方」を計算（正＝別シードだと遅い）
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
rows = []
for (op, i), g in X.groupby(['他者予測', 'focal']):
    same, cross = g[g['同じシード']], g[~g['同じシード']]
    rows.append({'他者予測': op, 'focal': i,
                 '完了歩数の差（別−同）': cross['完了歩数'].mean() - same['完了歩数'].mean(),
                 '回収本数の差（別−同）': cross['回収本数'].mean() - same['回収本数'].mean()})
D = pd.DataFrame(rows)
print('\n表B　別シードの相方にしたときの差（自分のシードごと）')
display(D.round(2))

def ci(x):
    x = np.asarray(x); n = len(x)
    return x.mean(), (T95[n - 1] * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan), n
print('表C　まとめ（平均 ± 95%CI）。0をまたがなければ「別シードの相方とは合わない＝慣習」')
for label, sub in [('他者予測あり', D[D['他者予測'] == 'あり']), ('他者予測なし', D[D['他者予測'] == 'なし']), ('両方まとめて', D)]:
    if sub.empty: continue
    for col in ['完了歩数の差（別−同）', '回収本数の差（別−同）']:
        m, h, n = ci(sub[col])
        print(f'  {label:8s} {col}: {m:+.2f} ± {h:.2f}  (n={n})')

# --- 図：完了歩数のヒートマップ ---
ops = [op for op in RUNDIRS if not X[X['他者予測'] == op].empty]
fig, axes = plt.subplots(1, len(ops), figsize=(5 * len(ops), 4.2), squeeze=False)
vmin, vmax = X['完了歩数'].min(), X['完了歩数'].max()
for ax, op in zip(axes[0], ops):
    m = X[X['他者予測'] == op].pivot(index='focal', columns='partner', values='完了歩数')
    im = ax.imshow(m.values, cmap='Blues_r', vmin=vmin, vmax=vmax)
    for (a, b), v in np.ndenumerate(m.values):
        ax.text(b, a, f'{v:.1f}', ha='center', va='center', color='black', fontweight='bold' if a == b else 'normal')
    ax.set_xticks(range(len(m.columns))); ax.set_xticklabels([f'相方 s{c}' for c in m.columns])
    ax.set_yticks(range(len(m.index))); ax.set_yticklabels([f'自分 s{c}' for c in m.index])
    ax.set_title(f'完了歩数（他者予測{op}、太字＝同じシード）')
fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label='歩（少ないほど速い）')
plt.show()
