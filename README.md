# 薪とりシミュレーション：世界モデルを持つ2体のエージェントの協調と慣習

世界モデル（Dreamer型のRSSM）を持つ2体の強化学習エージェントが、5×5のグリッドで薪を集める。
一緒に学習した相方と、ランダムに動く相方を入れ替えて組ませ、協調のしかたが「誰と育ったか」でどう変わるかを調べる。

## 問い

- 世界モデルどうしで一緒に学習すると、指示も通信もなしに分担の取り決め（慣習）が生まれるか。
- その取り決めは、相方が当てにならない相手に替わったときに崩れるか。崩れたあと、5試行のうちに立て直せるか。

## 環境（Study 1）

| 項目 | 設定 |
| --- | --- |
| 盤面 | 5×5のグリッド、全体が見える |
| 薪 | 8本。生えない。ブロックごとにランダムに配置し、5試行のあいだは同じ配置 |
| 出現場所 | エージェント0は左上、エージェント1（相方）は右下に固定 |
| 行動 | その場にとどまる・上・下・左・右（薪のマスに入ると自動で取る） |
| 報酬 | 共同：どちらかが薪を1本取ると、2体とも +1 |
| 移動コスト | 動いた本人だけが払う。既定は1歩 0.02 |
| 1試行 | 30歩（取り終わっても30歩まで続く） |
| 1ブロック | 同じ相方・同じ配置で5試行。世界モデルの記憶（内部状態）はブロックのあいだ引き継ぐ |

## エージェント

- 小さなRSSM（決定的状態128次元、確率的状態16次元）で、観測と報酬を予測する。
- 世界モデルは相方の次の行動も予測できる（他者予測ヘッド）。あり／なし／計画に使う、の3条件を比べる。
- 方策と価値は、世界モデルの中の想像（15歩先まで）で学習する（Dreamer式のactor-critic）。
- 学習は5試行ぶん（150歩）を1つの系列として行う。

## 条件

| 条件 | 学習のしかた |
| --- | --- |
| `--partner wm` | 2体とも世界モデルで、一緒に学習する（「世界モデル育ち」） |
| `--partner random` | エージェント0だけが世界モデルで学習し、相方はランダムウォーク（「ランダム育ち」） |

他者予測については、次の3条件を比べる（観測と学習ステップ数は揃える）。

| 条件 | オプション | 中身 |
| --- | --- | --- |
| なし | `--other_coef 0` | 相方の行動を予測しない |
| 補助 | `--other_coef 1.0`（既定） | 相方の次の行動を予測する頭を、補助課題として学習する |
| 計画 | `--other_coef 1.0 --plan_other` | 予測した相方の行動を、想像の中の計画に使う |

社会的不確実性を上げる条件として、移動コストを大きくした学習（`--move_cost 0.1`）も行う。

評価では、学習したときの相方のまま組ませる場合と、相方を入れ替えた場合を比べる。

| 組み合わせ | 種類 |
| --- | --- |
| 世界モデル育ち × 世界モデル育ちの相方 | 学習時のまま |
| 世界モデル育ち × ランダムウォーク | 入れ替え |
| ランダム育ち × ランダムウォーク | 学習時のまま |
| ランダム育ち × 世界モデル育ちの相方 | 入れ替え |

## 指標（試行ごと）

| 指標 | 意味 |
| --- | --- |
| `clear_time` | 薪を取り終わるまでの歩数（取り切れなければ30） |
| `collected` | 集めた薪の本数 |
| `share0` | エージェント0の取り分 |
| `moves_pre0` / `moves_post0` | 取り終わる前／後の移動回数 |
| `waste0` | 無駄足：直前3歩で近づいていた薪を相方に先に取られた回数 |
| `territory` | 2体が取った薪の位置の重心の距離 |
| `left_own_side` / `left_partner_side` | 取り残した薪が、盤面を対角線で二分した自分側／相方側のどちらにあったか |
| `focal_on_partner_side` | エージェント0が相方側で取った薪の本数 |

## 動かし方

### Google Colab（おすすめ）

`firewood_study1_colab.ipynb` を Colab で開き、ランタイムをGPU（T4やL4）にして、上から順に実行する。
結果は Google ドライブの `MyDrive/firewood_study1/` に保存され、セッションが切れても途中から再開できる。

| セル | 内容 |
| --- | --- |
| 1〜3 | GPUの確認、ドライブの接続、スクリプトの書き出し（移動コストもここで設定） |
| 4 | 学習時間の見積もり |
| 5 | 学習（条件 × シードを順番待ちで回す） |
| 6 | 入れ替え評価 |
| 7 | 学習曲線と評価の集計 |
| 8 | 動きのアニメーション（GIF） |

### 手元で

```bash
pip install -r requirements.txt

# 学習（1本あたり、L4で約2〜4時間）
python study1.py --partner wm     --seed 0 --outdir runs/wm_s0
python study1.py --partner random --seed 0 --outdir runs/random_s0

# 入れ替え評価
python study1.py --mode eval --focal runs/wm_s0:0     --partner_spec runs/wm_s0:1 --out eval/wmFocal_x_wm_s0.json
python study1.py --mode eval --focal runs/wm_s0:0     --partner_spec random       --out eval/wmFocal_x_random_s0.json
python study1.py --mode eval --focal runs/random_s0:0 --partner_spec random       --out eval/rndFocal_x_random_s0.json
python study1.py --mode eval --focal runs/random_s0:0 --partner_spec runs/wm_s0:1 --out eval/rndFocal_x_wm_s0.json

# アニメーション
python study1.py --mode render --focal runs/wm_s0:0 --partner_spec random --out gif/wm_x_random.gif
```

主なオプション：`--move_cost`（移動コスト）、`--other_coef`（他者予測の重み、0でなし）、`--plan_other`（他者予測を計画に使う）、`--blocks`（学習するブロック数、既定1000）、`--snapshots`（途中のスナップショットを残すブロック数）。

### シードをまたいだ組み合わせ（交差評価）

別々のシードで育った個体どうしを組ませ、取り決めのどこまでが共有され、どこからがペア固有かを見る。

```bash
python study1.py --mode eval --focal runs/wm_s0:0 --partner_spec runs/wm_s2:1 --seed 123 --out eval_cross/on_f0_p2.json
```

集計用のスクリプトはリポジトリの直下にある（Colabのセルとしても使える）。

| ファイル | 内容 |
| --- | --- |
| `compare_on_off.py` | 他者予測あり・なしのシードごとの比較表と図 |
| `crossplay.py` | 3×3のシード交差評価（移動コスト0.02） |
| `crossplay_cost010.py` | 同じく移動コスト0.1 |

## Phase 2：小さく育てて大きく試す（`phase2.py`）

`study1.py` に自分中心の視界（`--view`、既定は半径4で9×9）と盤面の大きさの指定を足したもの。
5×5で育った個体と10×10で育った個体を、薪の多い10×10の盤面で比べる。相方が視界から消える場面が生まれる。

```bash
# 5×5で学習（1000ブロック）、10×10で学習（250ブロック＝同じ総歩数）
python phase2.py --partner wm --seed 0 --outdir runs_p2/s5_wm_s0
python phase2.py --partner wm --seed 0 --size 10 --n_wood 32 --trial_len 120 --blocks 250 --prefill_blocks 5 --snapshots 0,50,125 --outdir runs_p2/s10_wm_s0

# 10×10・薪32本・120歩でテスト
python phase2.py --mode eval --size 10 --n_wood 32 --trial_len 120 --focal runs_p2/s5_wm_s0:0 --partner_spec random --seed 777 --out eval_p2/s5_wm_x_random_s0.json
```

追加の指標：`partner_visible0`（相方が視界に入っていた歩の割合）、`overlap`（2体が歩いたマスの重なり）。
Colabでは `firewood_phase2_colab.ipynb` を使う（保存先は `MyDrive/firewood_phase2/`）。

## 評価結果のファイル

Study 1・2 の評価結果（JSON）を、条件ごとのフォルダに置いている。学習済みモデル（`.pt`）は大きいので含めない。

| フォルダ | 中身 |
| --- | --- |
| `eval/` | 他者予測あり・移動コスト0.02。学習時の相方と入れ替えた相方での評価（3シード） |
| `eval_nop/` | 他者予測なし（`--other_coef 0`）で同じ評価 |
| `eval_c010/` | 他者予測あり・移動コスト0.1で同じ評価 |
| `eval_cross/` | シードをまたいだ組み合わせ（あり＝`on_`、なし＝`off_`）。`f`は注目個体のシード、`p`は相方のシード |
| `eval_cross_c010/` | 同じく移動コスト0.1（ありのみ） |

ファイル名の `wmFocal` は世界モデル育ち、`rndFocal` はランダム育ちの個体。`_x_wm` は世界モデルの相方、`_x_random` はランダムウォークの相方。

## 出力

| ファイル | 中身 |
| --- | --- |
| `runs/<条件>_s<シード>/trials.csv` | 学習中の試行ごとの指標 |
| `runs/<条件>_s<シード>/ckpt.pt` | 学習済みのモデル（大きいので、このリポジトリには含めない） |
| `runs/<条件>_s<シード>/snap_<ブロック>.pt` | 学習途中のスナップショット |
| `eval/<組み合わせ>_s<シード>.json` | 入れ替え評価の結果（試行ごとの平均と、全試行の記録） |
| `gif/*.gif` | 動きのアニメーション |

## 今後

- Phase 2 の本実験（事前に書いた予想と照らし合わせる）
- 他者予測を計画に使う条件を `phase2.py` にも入れる
- 視界の広いエージェントと狭いエージェントを組ませる、情報格差の設定
- シード数の追加

## ライセンス


MIT License（`LICENSE` を参照）
