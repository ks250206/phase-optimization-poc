# phase-optimization-poc

Li–P–Ge–S 四元系の**仮想**相平衡（固定 T, p・化学量論相）を題材に、ブラックボックス最適化手法（必須比較: 焼きなまし法 SA とベイズ最適化 BO）を同一条件で比較する静的 SPA。設計は [DESIGN.md](./DESIGN.md) を参照。

> **注意:** 相のエネルギー・安定性・イオン伝導率・体積はすべて合成データです。実在の Li–P–Ge–S 系の相図や物性を再現・予言するものではありません。

公開先（GitHub Pages）: https://ks250206.github.io/phase-optimization-poc/

## 実装状況（P0 + P1）

| 項目                                                                                | 状態 |
| ----------------------------------------------------------------------------------- | ---- |
| 純 TS の相平衡コア（下側凸包の厳密列挙・平衡相分率・E_hull・退化診断）              | ✅   |
| 探索ドメイン: 全四面体格子（N ≤ 200）/ 電荷中性断面（直接列挙）+ 元素範囲制約       | ✅   |
| シナリオ S0/S1/S2/S4（+ S3 界面ボーナス, S5 ノイズ・失敗）と seed 摂動・棄却理由    | ✅   |
| S6: seed ごとに相系を生成するランダム相系 + run ごとの別インスタンス（per-run f*）  | ✅   |
| 全探索リファレンス（f\*, 局所最大・basin 要約）                                     | ✅   |
| 手法: Random / Sobol / Greedy / **SA** / DE / GA / **BO**（GP Matérn 5/2 + EI）     | ✅   |
| P1 手法: CMA-ES / PSO / Parallel tempering / Simplicial DIRECT / MCTS               | ✅   |
| 既知値の再利用（ノイズなしでは同じ組成を再測定しない）                              | ✅   |
| 性能プロファイル（手法別の計算時間内訳・提案あたりコスト・内部診断値）              | ✅   |
| 共通初期設計・評価予算・重複コスト・optimizer RNG と独立なノイズ                    | ✅   |
| 多 seed ベンチマーク（Web Worker 並列、pause/cancel、無応答 worker の置換）         | ✅   |
| 統計: regret 分位・成功率・AUC・time-to-target・paired bootstrap + Holm 補正        | ✅   |
| 3D 四面体（Three.js）・定組成断面・2D フォールバック・収束プロット                  | ✅   |
| JSON（schema version + fixture hash）/ CSV エクスポート・インポート・IndexedDB 保存 | ✅   |
| CI（check / test / scenario 検証 / build / Playwright smoke）と Pages デプロイ      | ✅   |

未実装（P2 以降）: NSGA-II/III, MAP-Elites, GFlowNet などの多目的・QD 手法。

## 開発

要件: Node.js 26.x, pnpm 12.x, [Vite+](https://viteplus.dev/)（`vp`）。

```bash
vp install                 # 依存関係
vp dev                     # 開発サーバ
vp check                   # format + lint + type check
vp test                    # unit / integration（Vitest）
vp build                   # dist/ に静的ビルド（base は BASE_PATH、既定 /phase-optimization-poc/）
vp run validate:scenarios  # 全シナリオの凸包・リファレンス・景観の検証
vp run smoke               # build 済み dist を preview し、Chromium で worker と小ベンチを確認
```

ヘッドレスのベンチマーク:

```bash
SCENARIO=S1 BUDGET=256 SEEDS=30 SEED_OFFSET=1 vpx scripts/bench.ts
# 任意: ALGOS=sa,bo,random  PARAMS='{"t0":0.5}'  N=150  SCENARIO_SEED=3
# S6 を 30 個の別インスタンスで:
SCENARIO=S6 INSTANCES=1 SEEDS=30 SEED_OFFSET=1 vpx scripts/bench.ts
```

`scripts/bench.ts` の既定 `SEED_OFFSET` は 1000（開発・調整用 seed）。ハイパーパラメータ調整は 1000 番台で行い、UI の既定（seed 1〜）は評価用に分けています。

## GitHub Pages

`main` への push で `.github/workflows/pages.yml` がビルドとデプロイを行います（Settings → Pages → Source は GitHub Actions）。

## 構成

```
src/
  domain/          格子・組成・RNG・探索ドメイン（repair / 近傍 / 重み空間変換）
  thermodynamics/  相定義・下側凸包・平衡計算
  property/        シナリオ定義と目的関数（真値モデル）
  optimizers/      各手法（共通 Optimizer インターフェース）と GP
  benchmark/       ランナー（broker）・リファレンス・統計・エクスポート
  workers/         ベンチマーク / リファレンス用 module worker とスケジューラ
  visualization/   Three.js シーン・幾何
  components/      React UI
  app/             状態管理・設定・保存
tests/             unit / integration / e2e smoke
scripts/           シナリオ検証・ヘッドレスベンチ
```

## シナリオ

| ID  | 内容                                                                                                      |
| --- | --------------------------------------------------------------------------------------------------------- |
| S0  | 解析的な単峰関数（相図由来でない対照）                                                                    |
| S1  | 合成相ライブラリの平衡相組合せ + 相数ペナルティ                                                           |
| S2  | 孤立した LGPS 頂点と、それを囲む囮相の平坦領域（欺瞞的）                                                  |
| S3  | S1 + LGPS–Li7PS6 の界面ボーナス（最適点が混相領域内）                                                     |
| S4  | 狭い LGPS 盆地 + 大きな囮相を、電荷中性断面・Li 範囲制約上で                                              |
| S5  | S1 + 観測ノイズ（sd 0.15）と 5% の評価失敗                                                                |
| S6  | **ランダム相系**: seed ごとに 5〜9 個の化合物（電荷バランスした化学量論・エネルギー・伝導率・体積）を生成 |

S0〜S5 は再現用の固定問題で、Scenario seed は相のエネルギーと伝導率を小さく揺らすだけなので最適組成はほぼ変わりません（例: S1 は全 seed で LGPS）。S6 は相の組成そのものが seed で変わるため、最適点の位置と景観が問題ごとに異なります（60 seed で 36 通りの最適組成）。生成した相系は「非退化な凸包」「安定な生成相が 2 個以上」「log σ ≥ −4 の安定相が 1 個以上」を満たすまで引き直します（手法の成績は参照しません）。生成相は Li₂S–P₂S₅–GeS₂ 面上（電荷中性）にあり、5/10/20/25/50 原子の式単位なので N=100/200/400 の格子上に正確に乗ります。

**New instance per run seed**（S6 では既定で ON）を使うと、run seed i ごとに i 番目の有効な scenario seed のインスタンスを使います。同じ run seed の全手法は同じインスタンスを解くので、比較は対応のあるまま（paired）です。regret は各 run が解いたインスタンス自身の厳密な f* で測ります（JSON/CSV エクスポートにも run ごとの f* と scenario seed を記録）。

## 手法メモ

| 手法               | 要点                                                                                                                           |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| SA                 | 最良初期点から Metropolis。対称な整数移動 + 一様ジャンプ、幾何冷却                                                             |
| BO                 | GP（Matérn 5/2, ML-II）+ EI。Cholesky の逐次拡張、局所ハイパーパラメータ再探索、部分集合による事後 sd 上界で EI を厳密に枝刈り |
| CMA-ES             | 単体の独立座標（3 次元 / 中性断面は 2 次元）で (μ/μ_w, λ)-CMA-ES。単体外はペナルティ付き修復、格子間隔未満で再起動             |
| PSO                | 収縮係数つき gbest PSO。単体への射影（吸収境界）、初期設計で群を初期化                                                         |
| Parallel tempering | 幾何間隔の固定温度チェーン（既定 3 本）が予算を交互に使用、隣接チェーンで詳細釣り合いを満たす交換                              |
| Simplicial DIRECT  | 単体を重心でサンプルし、潜在的最適な単体を最長辺で二分割（パラメータなしの大域ベースライン、決定的）                           |
| MCTS               | Li → P → Ge の順に元素数を決める木（S は従属）。可行 prefix の trie、progressive widening、最良値バックアップの UCT            |

ノイズなしのシナリオでは、SA / DE / GA / CMA-ES / PSO / PT / DIRECT が「既に観測した組成」を再提案したとき、オラクルに送らず記憶した値を使います（予算を消費しない内部ステップとして診断値に記録）。ノイズありのシナリオ（S5）では再測定に意味があるため無効です。予算の数え方（オラクルに送った重複は 1 評価）は全手法共通のままです。

## メモ

- BO は B=256 で 1 run あたり約 1.4 秒（v1.0 の約 3.5 秒から短縮）。学習点は `maxTrain`（既定 256）で上限を設けています。他の手法は数ミリ秒です。
- ハイパーパラメータ（PT の温度・チェーン数、MCTS の UCT 定数など）は開発用 seed（1000 番台）で調整し、評価用 seed（1–30）では固定しています。
- 目的関数は相分率（体積分率）加重の log σ に、相数ペナルティ（S1 以降）と界面ボーナス（S3）を加えたものです。詳細は DESIGN.md §5。

## 参考結果（B=256, 30 seeds, seed 1–30, ε=0.1）

`scripts/bench.ts` による、評価 256 回時点の中央値 regret と成功率（regret ≤ ε）です。重複評価は全手法 0 回です。

| 手法               | S1 regret / 成功率 | S2 regret / 成功率 | S4 regret / 成功率 |
| ------------------ | ------------------ | ------------------ | ------------------ |
| BO                 | 0.000 / 90%        | 0.143 / 20%        | 0.000 / 100%       |
| SA                 | 0.000 / 97%        | 0.250 / 47%        | 0.000 / 60%        |
| CMA-ES             | 0.000 / 70%        | 0.250 / 27%        | 0.201 / 33%        |
| GA                 | 0.000 / 77%        | 0.250 / 23%        | 0.250 / 43%        |
| Parallel tempering | 0.219 / 47%        | 0.250 / 27%        | 0.000 / 73%        |
| Simplicial DIRECT  | 0.219 / 0%         | 0.207 / 0%         | 0.000 / 100%       |
| PSO                | 0.220 / 17%        | 0.335 / 10%        | 0.250 / 27%        |
| DE                 | 0.220 / 17%        | 0.341 / 7%         | 0.000 / 63%        |
| Greedy             | 0.438 / 23%        | 0.335 / 13%        | 0.000 / 100%       |
| MCTS               | 1.021 / 0%         | 0.536 / 3%         | 0.202 / 23%        |
| Random             | 1.072 / 0%         | 0.622 / 0%         | 0.250 / 27%        |
| Sobol              | 1.054 / 0%         | 0.777 / 0%         | 0.250 / 23%        |

- **S1**: BO と SA が上位で、両者の差は有意ではありません（Holm 補正後 p = 0.86）。CMA-ES・GA も BO と有意差なし（p ≈ 0.07–0.09）。
- **S2**: LGPS が孤立した頂点で、その周囲を囮相（regret 0.25）の平坦な領域が覆う景観です。成功率は SA が最も高い一方、BO は中央値 regret が最小（LGPS 近傍の 2 番目の局所解に安定して到達）で、指標によって順位が変わります。
- **S4**: 電荷中性断面（N=400, 972 点）。点数が少なく予算の 26% を評価できるため、BO・DIRECT・Greedy が 100% に達します。
- DIRECT は決定的なので、seed によらず同じ結果になります（S1/S2 は IQR 幅 0）。

### S6: ランダム相系 30 インスタンス（scenario seed 0–29, run seed 1–30, B=256）

| 手法               | regret 中央値 [IQR]  | 成功率 | AUC   |
| ------------------ | -------------------- | ------ | ----- |
| SA                 | 0.000 [0.000, 0.316] | 63%    | 0.802 |
| CMA-ES             | 0.000 [0.000, 0.179] | 70%    | 0.889 |
| GA                 | 0.137 [0.000, 0.561] | 50%    | 0.998 |
| BO                 | 0.144 [0.000, 0.225] | 47%    | 0.524 |
| PSO                | 0.144 [0.074, 0.439] | 40%    | 0.774 |
| Parallel tempering | 0.150 [0.000, 0.423] | 47%    | 0.935 |
| Simplicial DIRECT  | 0.208 [0.066, 0.395] | 30%    | 0.886 |
| DE                 | 0.296 [0.166, 0.535] | 17%    | 1.270 |
| Greedy             | 0.415 [0.000, 1.021] | 33%    | 0.843 |
| Sobol              | 0.892 [0.769, 1.362] | 0%     | 1.466 |
| MCTS               | 0.974 [0.529, 1.383] | 0%     | 1.425 |
| Random             | 1.129 [0.853, 1.574] | 0%     | 1.513 |

- 上位（SA・CMA-ES・GA・BO・PSO・PT・DIRECT・DE）の間には Holm 補正後で有意差がなく、Greedy・Sobol・MCTS・Random は有意に劣ります。
- BO は AUC が最小（序盤の改善が最も速い）一方、最終的な成功率は SA・CMA-ES より低めです。固定シナリオ（S1）で BO/SA が抜けていた順位は、問題を変えると崩れます。手法のパラメータは S1 の開発用 seed で調整しているため、S6 はその過適合を確かめる用途にも使えます。
