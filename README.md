# phase-optimization-poc

Li–P–Ge–S 四元系の**仮想**相平衡（固定 T, p・化学量論相）を題材に、ブラックボックス最適化手法（必須比較: 焼きなまし法 SA とベイズ最適化 BO）を同一条件で比較する静的 SPA。設計は [DESIGN.md](./DESIGN.md) を参照。

> **注意:** 相のエネルギー・安定性・イオン伝導率・体積はすべて合成データです。実在の Li–P–Ge–S 系の相図や物性を再現・予言するものではありません。

公開先（GitHub Pages）: https://ks250206.github.io/phase-optimization-poc/

## 実装状況（P0）

| 項目                                                                                | 状態 |
| ----------------------------------------------------------------------------------- | ---- |
| 純 TS の相平衡コア（下側凸包の厳密列挙・平衡相分率・E_hull・退化診断）              | ✅   |
| 探索ドメイン: 全四面体格子（N ≤ 200）/ 電荷中性断面（直接列挙）+ 元素範囲制約       | ✅   |
| シナリオ S0/S1/S2/S4（+ S3 界面ボーナス, S5 ノイズ・失敗）と seed 摂動・棄却理由    | ✅   |
| 全探索リファレンス（f\*, 局所最大・basin 要約）                                     | ✅   |
| 手法: Random / Sobol / Greedy / **SA** / DE / GA / **BO**（GP Matérn 5/2 + EI）     | ✅   |
| 共通初期設計・評価予算・重複コスト・optimizer RNG と独立なノイズ                    | ✅   |
| 多 seed ベンチマーク（Web Worker 並列、pause/cancel、無応答 worker の置換）         | ✅   |
| 統計: regret 分位・成功率・AUC・time-to-target・paired bootstrap + Holm 補正        | ✅   |
| 3D 四面体（Three.js）・定組成断面・2D フォールバック・収束プロット                  | ✅   |
| JSON（schema version + fixture hash）/ CSV エクスポート・インポート・IndexedDB 保存 | ✅   |
| CI（check / test / scenario 検証 / build / Playwright smoke）と Pages デプロイ      | ✅   |

未実装（P1）: CMA-ES, PSO, parallel tempering, DIRECT / pattern search, MCTS、性能プロファイリング。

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
# 任意: ALGOS=sa,bo,random  PARAMS='{"t0":0.5}'  N=150
```

`scripts/bench.ts` の既定 `SEED_OFFSET` は 1000（開発・調整用 seed）。ハイパーパラメータ調整は 1000 番台で行い、UI の既定（seed 1〜）は評価用に分けています。

## GitHub Pages の有効化

`main` への push で `.github/workflows/pages.yml` がビルドとデプロイを行います。初回のみリポジトリの **Settings → Pages → Build and deployment → Source** を **GitHub Actions** に設定してください。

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

## メモ

- BO は 1 回の提案ごとに GP の ML-II グリッド探索（`refitEvery` ごと）と EI 最大化を行うため、B=256 で 1 run あたり数秒かかります。学習点は `maxTrain`（既定 256）で上限を設けています。
- 目的関数は相分率（体積分率）加重の log σ に、相数ペナルティ（S1 以降）と界面ボーナス（S3）を加えたものです。詳細は DESIGN.md §5。

## 参考結果（B=256, 30 seeds, seed 1–30, ε=0.1）

`scripts/bench.ts` による、収束時点の中央値 regret と成功率（regret ≤ ε）です。

| 手法   | S1 regret / 成功率 | S2 regret / 成功率 | S4 regret / 成功率 |
| ------ | ------------------ | ------------------ | ------------------ |
| BO     | 0.000 / 90%        | 0.250 / 3%         | 0.000 / 100%       |
| SA     | 0.000 / 80%        | 0.250 / 3%         | 0.265 / 17%        |
| Greedy | 0.438 / 23%        | 0.304 / 13%        | 0.000 / 100%       |
| DE     | 0.220 / 10%        | 0.344 / 3%         | 0.201 / 47%        |
| GA     | 1.086 / 7%         | 0.381 / 0%         | 0.300 / 20%        |
| Random | 1.072 / 0%         | 0.546 / 0%         | 0.250 / 27%        |
| Sobol  | 1.054 / 0%         | 0.723 / 0%         | 0.250 / 23%        |

- S1 では BO と SA が他を有意に上回り（Holm 補正後 p ≤ 0.003）、両者の差は有意ではありません（p = 0.135）。
- S2 は狭い LGPS 頂点（格子上 2 点）と近傍の囮相が作る欺瞞的な景観で、ほとんどの手法が regret 0.25 の局所解に捕まります。
- S4（電荷中性断面, N=400, 972 点）は格子が疎で近傍が限られるため、SA は重複評価が多く（平均 173 回）、BO と Greedy が有利です。
