# Phase Optimization PoC — Li–P–Ge–S 固体電解質探索 設計書

- Status: implemented — P0・P1 と P2 の温度断面（S7/S8・相図断面）まで / v0.3（§12）
- Mandatory comparison: Simulated Annealing (SA) + Bayesian Optimization (BO); neither may be omitted from the MVP.
- Repository: ks250206/phase-optimization-poc
- Target: GitHub Pages (static SPA)
- Language: TypeScript throughout
- Scientific scope: synthetic, thermodynamically consistent quaternary equilibrium (fixed T,p for S0–S6; temperature-dependent solids + liquid for S7/S8 and sections, §4.4) + black-box optimizer benchmark

## 1. 目的と非目的

Li–P–Ge–S系硫化物固体電解質を題材に、相図に由来する多峰性、相境界、狭い優良相領域、組成制約を持つ探索問題を人工的に構築する。ベイズ最適化（BO）だけでなく、焼きなまし法（SA）、差分進化（DE）、CMA-ES、遺伝的アルゴリズム（GA）、粒子群（PSO）、その他の手法が、同一の組成空間・評価回数・初期条件でどの程度優れた探索を行うか比較する。

最終成果は、3D相図と探索履歴を見ながら、手法の得意不得意を定量的に検証できる再現可能な研究用Webアプリ。最適な手法を一つに決め打ちせず、評価予算、ノイズ、探索景観、制約ごとに結論を分ける。

非目的：実在のLi–P–Ge–Sの相図やイオン伝導率の再現、実験・DFT結果の予言、CALPHADデータベースの代替。化合物名は実在系に着想を得るが、エネルギー、相安定性、物性、合成条件はすべて仮想値と明示する。初版は固定温度・圧力、閉鎖系、化学量論相のみ。その後、温度依存の簡易モデル（固相エントロピー + 液相、§4.4）を S7/S8 と相図断面に追加した。CALPHAD 級の温度依存・固溶体・非平衡・電気化学開放系は今後の拡張。

## 2. 技術スタックとデプロイ

| 層 | 採用 |
|---|---|
| Runtime (development/CI) | Node.js 26.x |
| Package manager | pnpm 12.x |
| Unified tooling | Vite+ (vp: Vite, Vitest, Oxlint, Oxfmt, etc.) |
| Frontend | Vite / React / strict TypeScript |
| Styling | Tailwind CSS + CSS custom properties + Geist / Geist Mono |
| 3D | Three.js (直接利用、または薄いReact adapter) |
| 2D plots | SVG/Canvas; 軽量なチャート層 |
| Numerical core | Pure TypeScript / Float64Array |
| Parallel execution | Dedicated Web Workers (module workers) |
| Storage | IndexedDB (runs, snapshots), localStorage (settings), JSON/CSV export |
| Hosting | GitHub Pages / GitHub Actions |
| Backend/Python | MVPでは不要 |

Node 26とpnpm 12の実在・互換性はpnpm公式インストールガイドで確認。Vite+はViteを包含するので二重のビルド環境を作らない。導入時点でNode 26上でのネイティブ依存の互換性をCIで確認し、exact patchをpackageManager/.node-version/lockfileで固定する。ツールチェーンを勝手にダウングレードしない。

GitHub Pagesのproject site用baseは /phase-optimization-poc/。SPAはhash navigationまたは単一ページとし、深いURLの404を避ける。Workerは new Worker(new URL(..., import.meta.url), { type: 'module' }) によりViteで解決し、フォント・モデル・CSVはbase相対にする。実行時にAPIキーやネットワーク接続を要求しない。npm依存・フォントはビルド時に取り込み、外部CDNを必須にしない。

## 3. 組成空間

元素順序は常に [Li, P, Ge, S]。原子分率 x_i >= 0、sum(x_i) = 1。組成は四面体（3自由度）として表す。計算では浮動小数点の組成ではなく、整数格子 k = (kLi,kP,kGe,kS), sum(k)=N, x=k/N を正規表現とする。格子キーは4整数のcanonical encoding。N=100 (1 at.%刻み) の全空間は C(103,3)=176,851点。N=50は23,426点、N=200は1,373,701点。初期既定はN=100。LGPS組成 [10,2,1,12]/25=[0.40,0.08,0.04,0.48] はN=100で正確に表現される。すべての線化合物が格子上にあるわけではなく、相図の節点は厳密な化学量論座標で描画する。基準最適値は各実験の格子に対して定義し、連続空間での大域最適と混同しない。

探索ドメインを切り替える：

1. Full tetrahedron: 四面体全域、元素端成分・非電解質領域も含めた汎用テスト。
2. Sulfide screening: Li(+1), P(+5), Ge(+4), S(-2) と仮定した電荷中性断面。kLi+5kP+4kGe=2kS、同値に3kLi+7kP+6kGe=2N。LGPS近傍への元素範囲制限も設定可能。
3. Optional region of interest: Li/P/Ge/Sの上下限、Ge置換率など。探索可能集合が空なら実行前にエラー。

電荷中性断面は4元素でも2自由度であり、Full tetrahedronと別のベンチマークとして扱う。固定酸化数はスクリーニング上の仮定であって、すべてのLi–P–Ge–S組成に物理的に課す条件ではない。

組成修復：連続手法はまずsimplexへEuclidean projection、次に格子へ最大剰余丸め（固定tie-break）。制約付きの場合は事前構築した有効格子集合から最近傍（Euclidean distance、同距離はcanonical key順）を選ぶ。SA/GAの局所変異では通常格子は整数原子数の移送、電荷中性格子は整数零空間の差分または有効点近傍を使用。例 d=(-2,0,1,1), d=(-7,3,0,4) は上記中性条件を保存する。境界、狭いROIによる連結性を検査し、対称なglobal jumpを混ぜる。修復で探索が偏る可能性があるため、射影・棄却・重複率も記録する。

## 4. 熱力学モデル

### 4.1 ギブスの相律と質量収支

一般のギブスの相律 F=C-P+2。固定T,pにおいて F=C-P=4-P。通常の非退化な平衡では最大4相。ここでFは相平衡の示強自由度であり、相分率が自由に変わることと区別する。特殊な縮退条件の多相共存を一般則で禁止するのではなく、初版は縮退しない人工モデルに限定する。

各相 j に組成 c_j、原子当たり自由エネルギー g_j (eV/atom)、仮想Liイオン伝導率 sigma_j (S/cm)、仮想原子体積 v_j を割り当てる。温度・圧力は固定（表示上の既定値 300 K、1 bar、物性値の実測とは無関係）。

任意の全体組成 x における平衡：

    G_eq(x) = min over lambda sum_j lambda_j * g_j
    subject to sum_j lambda_j * c_j = x
               lambda_j >= 0, sum_j lambda_j = 1

lambda_j は原子数基準の相分率。体積分率 phi_j = lambda_j*v_j / sum_k(lambda_k*v_k)。この区別をUIにも表示する。4元素の質量収支を使った線形計画の基本解には最大4つの非零相分率が存在する。組成を単純に色分けするのではなく、各相領域は自由エネルギー最小化から導出する。

### 4.2 相ライブラリ（初期例、全値synthetic）

| Phase ID | Formula | g (eV/atom) | log10 sigma (S/cm) |
|---|---|---:|---:|
| Li | Li | 0 | -10 |
| P | P | 0 | -10 |
| Ge | Ge | 0 | -10 |
| S | S | 0 | -10 |
| li2s | Li2S | -0.80 | -9 |
| p2s5 | P2S5 | -0.55 | -10 |
| ges2 | GeS2 | -0.65 | -10 |
| li3ps4 | Li3PS4 | -0.90 | -3.8 |
| li4ges4 | Li4GeS4 | -0.88 | -4.0 |
| li7ps6 | Li7PS6 | -0.93 | -3.2 |
| li4p2s7 | Li4P2S7 | -0.82 | -5.0 |
| li2ges3 | Li2GeS3 | -0.86 | -4.5 |
| lgps | Li10GeP2S12 | -1.00 | -2.2 |

各gは単なるfixture候補。これらの化合物がすべて安定相になるとは仮定せず、計算された凸包で決定する。元素端成分のg=0は参照状態で、四面体全域でLPが実行可能になる。全相の初期v_j=1（相対体積）を仮定し、設定変更に対応する。元素・非電解質のsigmaはテスト用のLiイオン伝導率であり、電子伝導率ではない。高電子伝導性や合成困難性は別の合成ペナルティ/制約として扱う。

Scenario generator: 相エネルギー、物性、仮想相の座標をseed付きで変化させ、複数の合成可能なfixtureを作る。擬似線化合物は有理数組成、必要に応じ固定酸化数の電荷中性を満たす。生成後に凸包・質量収支を検証し、目的の景観が成立しないseedは明示的に不採用（理由を記録）。手法の成績を見てseedを選ばない。

### 4.3 下側凸包と相平衡ソルバー

組成の3独立座標とgを使った4次元空間のlower convex hullを計算。初版は相数13程度なので全4相組合せ（13 choose 4 = 715）を列挙する正確性優先の実装でよい。

1. 4相の組成列を行列 A=[c_a,c_b,c_c,c_d] とする。
2. 非特異ならpivot付きGaussian eliminationで A^T mu = g を解く。
3. 全相kについて g_k - mu·c_k >= -eps を満たす面のみlower facetとして採用。単なるDelaunay分割は使用しない。
4. 各面のA^-1とtetra AABB、支持平面、相IDをキャッシュ。
5. 評価時にlambda=A^-1 xを計算し、非負・和・組成残差を確認。共有境界では複数面から同じG_eqが得られることを検証。微小な負値は許容誤差内のみ丸め、再正規化後に再検証する。
6. lambda>eps の相をactive phasesとし、G_eq=mu·x。体積分率、局所支持平面mu、相IDを返す。組成が領域外なら黙って近似せず診断エラー。

epsの既定は組成1e-9、エネルギー1e-9 eV/atom、条件数による閾値もテスト。重複組成は最小エネルギー相だけを凸包候補にする。5個以上の共面点など非単体のlower facetが検出されたらMVPのfixture生成時に拒否し、縮退フラグを返す。境界での複数の同価な基本解はcanonical tie-breakで決定する。全空間を覆うこと、facet間の重複内部がないこと、相図の連続性を確認。相数が増えたら4D convex-hull/LPライブラリやWASMへの置換を検討。

相jの安定性指標 E_hull(j)=g_j-G_eq(c_j)>=0。任意組成xのE_hullを語る場合は、仮想的な候補相g_candidate(x)を別途定義して差を取る必要がある。平衡状態のG_eqを再び引いてゼロになる値を最適化目的にしない。初版は安定性表示（既知候補相のE_hull）と物性最適化を分離する。

固定T,pなので真の温度相図ではない（温度依存の簡易モデルは §4.4）。固溶体を追加するときは相ごとの連続G_j(x,T)と共通接平面を扱い、離散サンプル点を別々の物理相として数えない。グリッド近似の収束と相ラベル統合を別途検証する。

### 4.4 温度依存モデル（S7 / S8・相図断面）

S0〜S6 は上記の固定 T（T_REF = 300 K）のまま。S7 / S8 と相図断面だけが温度依存モデルを使う（全値 synthetic）。

- 固相: G_j(T) = g_j − (T − T_REF)·s_j。s_j は原子あたりエントロピー（meV/(atom·K)、未指定は 0）。T_REF では §4.3 と同一。
- 液相（1 相の連続モデル）: G_L(y, T) = Σ y_i·ΔH_i·(1 − T/Tm_i) + kT Σ y_i ln y_i + Σ Ω_ij y_i y_j + Σ W_ijS y_i y_j y_S + B(y) (+ offset)。B はイオン融体の安定化項 −ē·softmin(C, A)（C = y_Li + 5y_P + 4y_Ge, A = 2y_S: 陽イオン電荷と陰イオン電荷の小さい方、幅 δ で平滑化）。勾配・ヘッセ行列は解析式。
- T_REF での安全性: 固相の凸包より液相が常に上にあるよう、必要なら一定の offset で持ち上げる（`liquidAboveReference`、余裕 10 meV/atom）。これにより固定 T シナリオの断面は T_REF でオラクルと一致する。
- 平衡: 固相凸包の点位置決め → その支持平面より液相が上にあるかの証明（液相グリッドの局所最小と、粗いグリッドが盆地を隠しうる斜面上の点からの Newton pricing、および x からの Newton）→ 失敗時は固相 + 液相グリッド + x の均一液相を列とする改訂単体法、複数液相の active-set Newton（液相ごとの元素量を変数とし、共通接平面・KKT・接平面証明つき。平面より下の固相・液相は追加して再計算）、列生成。結果は G、相リスト（固相 + 液相組成、不混和なら複数液相）、化学ポテンシャル。
- 数値上の注意: 液相の微量元素（y ≪ 1）は ln y の項で Newton が遅くなるため、希薄近似（y_e ← y_e·exp(−Δμ_e/kT)）の補正ステップを挟み、1e-30 未満でさらに減る向きの微量元素は固定する（相補性）。ヘッセ行列は対角スケーリングしてから Cholesky 分解する。
- 目的関数（S7 / S8）: 合成温度での平衡相をそのまま急冷したとみなし、液相はガラス（log σ = clamp(a + b·x_Li)）として §5 と同じ体積分率対数混合・相数ペナルティを適用。
- 探索変数: 温度は等間隔レベル（S7 / S8 は 400〜1200 K、17 レベル）として組成格子との直積に入る。連続手法は重心座標 + t ∈ [0, 1]、近傍は組成の移動 + 温度 ±1 レベル。旧シナリオの結果とは比較不能（S0〜S6 は不変）。
- 断面: 擬二元（式単位で (1−x)·A + x·B、縦軸 T）と擬三元（A–B–C 面、等温）を任意の端成分で計算し、平衡相の組合せで領域分けする。擬二元の結合線上に乗らない相（off-join 相）も現れる。
- 不変反応（擬二元）: p 固定で F = C − P + 1 = 0 の反応は断面上で水平線になる。格子の行間で相の組合せが変わる隣接列の連なりを、全列同じ温度で二分法（同時評価で、温度が揃わない列はすぐ分かれる）にかけ、粗い幅に達したら代表列だけを 0.02 K まで詰める。T* ± 0.1 K で実際に組合せが変わる列の相（固相 + 組成の一致する液相）から質量収支の零空間を求め、1 次元で全相が関与し、ΔG(T) が T* で符号を変える（加熱側で生成側が安定）ものを不変反応として採る。固相だけの反応は式単位の整数係数で表示する。

検証: 四面体全体（S の乏しい金属的組成を含む）・300〜2000 K の乱択 3 万状態（S7 と S8 の 3 インスタンス）で、質量収支と「どの固相・液相（1/40 グリッド）も支持平面より 1e-6 eV/atom 以上下にない」ことを確認済み（2〜3 液相の不混和を含む）。

## 5. 仮想物性と目的関数

Gibbs相律は物性値を決めないので、熱力学エンジンとtransport proxyを明確に分離する。

既定のイオン伝導率は体積分率による対数混合（幾何平均）の人工モデル：

    logSigma_mix = sum_j phi_j * log10(sigma_j)
    f_cond(x) = logSigma_mix - beta * (1 - sum_j phi_j^2)

beta>=0 は人工的な異相界面ペナルティ（log10単位）。異相混合が不利になる景観を作る。必要なら直列・並列境界やBruggeman近似を切替可能にするが、どれも実測値ではない。1次目的は f_cond の最大化。sigma floorでlog(0)を防ぐ。試料合成プロセス・粒界・非晶質・電子伝導は実在材料の挙動を保証しない。

難易度別scenario（各scenarioの完全パラメータとseedを保存）：

- S0 / Smooth control: 既知の単峰性simplex関数。ソルバー/アルゴリズム健全性確認用、相図由来ではないことを明示。
- S1 / Phase competition: 上記の平衡相モデル。LGPS、Li3PS4、Li4GeS4などに異なる高スコア候補を持たせる。実際に凸包上にあるか検査。
- S2 / Narrow basin: LGPS近傍と遠い高伝導候補に異なる相領域幅を持たせる。人工相の配置と相エネルギーを調整して狭い領域を生成し、全探索で幅と多峰性を確認。
- S3 / Interface-assisted proxy: 複数相混合時の仮想促進項（例えば gamma*phi_a*phi_b または相分率の特定範囲でのボーナス）を追加し、線化合物の点だけでなく混合領域の内部に良好な組成を作る。人工仮定として明示する。
- S4 / Charge-neutral and bounded: 中性格子・元素範囲制約をS1/S2に適用。
- S5 / Noisy experiments: 同じ真の関数に独立のseed付き観測ノイズ（log10 sigmaの標準偏差0.05/0.15等）とオプションで失敗率を付与。失敗も試行予算に含める。
- S7 / Synthesis temperature: §4.4 の温度依存モデル。LGPS はエントロピー安定化相で、合成温度の窓（約 700〜1000 K）の中でのみ単相になる。探索変数は組成 + 合成温度。
- S8 / Random thermal system: S6 のランダム相系に相ごとのエントロピーを乱数で与えた温度依存版。

線化合物＋幾何平均モデルだけでは最適解が相節点に偏る。S0/S3と複数の独立fixtureを設けてそのバイアスを評価し、必要なら固溶体拡張を追加する。人工相や物性データ、最適組成を探索器には公開しない（ユーザー表示・oracle内部と探索器のAPIを分離）。

二次目的（後続）：Ge含有率（資源コストの仮想proxy）を最小化し、伝導率・コスト・相純度のPareto frontを求める。Ge原子分率を実際の価格や供給リスクと同一視しない。単目的と多目的を別のランキングにする。

## 6. 最適化アルゴリズム

**焼きなまし法（SA）とベイズ最適化（BO）は最初の提案に由来する必須比較対象であり、いずれもP0のリリース要件とする。** UIの初期選択はSA・BO・Random。各手法は同じ評価予算、初期観測、可行組成集合、seedで比較し、全探索は有限格子上の真値基準として独立実行する。SAとBOのどちらかを後回しにした実装をMVP完了とはしない。

| 手法 | 実装の要点 | 優先度 |
|---|---|---|
| Exhaustive enumeration | 格子の真値（reference only） | P0 |
| Random | 有効格子から一様サンプル、重複なし | P0 |
| Sobol / quasi-random | 低偏差列、simplex対応と射影による偏りを検証 | P0 |
| Greedy local | SAとの対照、近傍改善のみ | P0 |
| Simulated annealing | 対称な近傍、Metropolis、冷却スケジュール、best-so-far | P0 |
| Differential evolution | DE/rand/1/bin + simplex repair | P0 |
| Genetic algorithm | tournament, crossover, integer mutation, elitism | P0 |
| Bayesian optimization | GP Matérn 5/2 + EI、観測の標準化、Cholesky、jitter | P0 |
| CMA-ES | 3独立座標の平均・共分散・step size更新、境界修復 | P1 |
| Particle swarm | 3独立座標の位置・速度、pbest/gbest | P1 |
| Parallel tempering | 複数温度chain + 詳細釣り合いを満たすswap | P1 |
| DIRECT / pattern search | 低次元大域・局所対照、simplex制約対応 | P1 |
| MCTS | 元素の整数個数をcanonical順に決める木、制約prefix pruning | P1 |
| NSGA-II / III | Pareto ranking / diversity | P2 |
| MAP-Elites | Li量・Ge量・相分率などdescriptorごとのelite | P2 |
| GFlowNet | 多峰性の高報酬組成を生成する分布学習、学習コストを別計測 | P3 |

SAのproposalは通常格子では元素対を一様選択して原子1個を移送し、不可能ならself-loop（不正組成はoracleへ送らない）。中性格子は対称な整数移動集合を用いる。asymmetric proposalを採用するならHastings補正。SA acceptance = min(1, exp((f_new-f_old)/T))。Tは仮想温度であり、物理温度とは異なる。初期値T0、終端Tendを設定し、既定の幾何冷却は T(t)=T0*(Tend/T0)^(t/max(1,B-1))（tは初期設計後の評価インデックス、Bは残り評価予算）。悪化遷移の受理数、棄却率、温度、現在値、best-so-farを保存し、温度パラメータは開発用シナリオで選ぶ。Parallel temperingはbeta=1/Tで swap acceptance=min(1,exp((beta_i-beta_j)*(f_j-f_i)))。全chainの評価を合算する。

BOは3独立組成座標（または中性断面の2座標）でGPを学習。最大化に対するEIは d=mu-f_incumbent-xi、z=d/s、EI=d*Phi(z)+s*phi(z)（sはGP事後標準偏差、sがほぼ0ならmax(0,d)）。ノイズありではincumbentの定義（事後平均等）を別途明記する。候補点でのEI計算は真値oracleを使わない。大規模候補集合は低偏差候補集合＋局所候補で近似し、候補数を記録。GPはO(n^3)のためbudgetが大きい場合、incremental Choleskyまたはサブセット等を別variantとして明示し、性能比較に計算コストを含める。MCTSの中性・上限条件は残り整数カウントから実現可能なprefixを事前DP等で判定。GFlowNet/多目的手法はMVPの必須要件にしない。

各手法は共通ask/tell interface。noisy scenarioでは評価値の再取得を許可する。deterministic scenarioでも全手法で同じ計数規則を適用し、oracleに送った重複点はキャッシュヒットでも評価予算1を消費する。未送信の無効提案・resampleは予算外だが回数と計算時間を記録する。修復後の実際の組成をtellする。停止時に予算を超過しない。

## 7. 公平なベンチマーク

### 7.1 Protocol

- Reference workerは全探索で同一の有限格子Dに対し f*=max_D f(x) を算出。最適点集合（許容差内）と、必要なら全真値フィールドを保存。探索器とreferenceの状態/APIを分離し、アルゴリズムが真値表や相図を参照することを禁止。
- Default: budget checkpoints 32, 64, 128, 256, 512, 1024; seed 30本/scenario; 事前固定の複数scenario seed。精密比較は50–100本に拡張。全手法の評価回数上限をそろえる。MVPは同じ最大予算内で逐次履歴のcheckpointを比較（冷却等が予算依存であることを明記）。個別budgetで再実行する比較も選択可。
- 共通初期設計は各run seedに対して16個の異なる有効点（seeded uniformまたは指定design）を共有し、16評価を予算に含める。SAは初期集合のbestから開始、population methodは16個を集団として初期化、BOは全16点を学習。比較予算が16未満なら禁止または初期数を全手法同時変更。
- 各候補への観測（成功・失敗・再測定含む）を1評価と数える。duplicate requests/unique points/repair count/invalid proposalsを別計測。計算キャッシュの有無で予算定義を変えない。reference全探索と描画サンプルの計算を探索予算に含めないが、個別に計時する。
- 一つの評価は組成・oracle scenarioから決定され、真の目的値は原則非公開。観測ノイズは同じscenario/seed/point/replicate-indexから決定し、探索器の乱数系列と分離。オフライン評価者のみ真値を用いる。
- ハイパーパラメータは開発用scenario seedで選び、評価用seedでは固定。tuning costを報告。手法を途中で追加しても元のrun設定を上書きしない。
- Serial algorithmのworker内評価順序は固定。並列にする単位は独立run。比較時にworker数・端末・ブラウザ・実行モードを記録し、wall clockとCPU計算負荷は別に比較。

### 7.2 Metrics

Primary: simple regret r_n=f* - max_{i<=n} f_true(x_i)（ノイズありでは探索済み真値bestと、探索器が推薦した点の真値regretを別表示）。初期点を含める。最終regretの中央値、IQR、bootstrap CI、成功率（r<=epsilon、既定epsilon=0.1 log10 S/cm）、評価回数対best-so-far、time-to-target（未到達は打切り）、regret曲線のAUC。AUCの定義はチェックポイントに依存しない逐次離散和 / budget。必要に応じて正規化regret（referenceの範囲が正の場合のみ）。

Secondary: unique sample count、coverage、相領域訪問数、oracle実行時間、optimizer overhead、elapsed time、peak memoryの取得可能な範囲。信頼区間を表示し、単一seedを代表成績としない。paired seed差をbootstrapで評価し、複数検定ならHolm補正。複数scenarioを集約する場合、scenario別順位を等重みで報告して単位差を隠さない。

Multiobjective (P2): reference Pareto front、hypervolume（共通reference pointと正規化）、IGD+、多様性。MAP-Elitesはcoverage/QD scoreを別集計。単目的leaderboardに混ぜない。

## 8. UI / 3D visualization

### 8.1 Design principles

[Vercel design.md](https://vercel.com/design.md) の方針を参照する。Geist/Geist Mono、ニュートラル主体、明快な階層、単一のグリッド、根拠となるデータの可視化を採用。Vercelの公式製品・ロゴを模倣せず、独立した研究ツールとする。一般的なSaaSの装飾的カード群、無意味なグラデーション、巨大なhero、過剰な丸角・影を避ける。

- Desktop: 12-column grid、左のconfig rail 280–320px、中央の相図・下部のconvergence plot、右の組成inspector（必要時）。
- Mobile: configを開閉可能にし、3D view → selected composition → benchmark plotsの順に縦配置。
- Light/Darkはsystem preferenceに追随し、既定では独立したテーマ切替UIを設けない。CSS変数でbackground/foreground/border/surface/muted/algorithm/phaseを定義。科学データの色のみ意味を持たせ、色覚多様性に配慮したpalette + 線種/記号/テキストを併用する。
- KPIはbest log sigma、reference regret、oracle callsを控えめに表示。仮想データの明示と単位・凡例・不確実性を常に維持。fontは本文14–16px、数値はGeist Sansのtabular numerals（Monoはコード・識別子等のみ）、余白は4/8px基準。

### 8.2 Layout and interactions

    Phase Optimization / Li–P–Ge–S                       Model | Run | Results
    -------------------------------------------------------------------------
    Scenario / domain      Quaternary phase diagram          Composition
    Grid / bounds          [tetrahedron + paths]             Li P Ge S
    Algorithms             [legend | slice | controls]       phase fractions
    Budget / seeds                                          G_eq / sigma
    Start / pause / cancel                                  stability details
    -------------------------------------------------------------------------
    Convergence: median + IQR, evaluation count axis, exact reference
    Algorithm ranking / metrics / selected run history / export

View modes: (1) phase coexistence tetrahedra, (2) objective field, (3) optimization samples/path, (4) charge-neutral plane/constant-element section, (5) selected algorithm comparison. Allow combination of wireframe + translucent coexistence meshes + markers without obscuring boundaries. Orbit/pan/zoom/reset, click-pick composition, keyboard accessible numeric composition inspector, time scrubber, play/pause, phase legend and toggles. Show actual LGPS marker at its barycentric coordinate. Surface/volume color interpolates only within compatible cells; objective interpolation crossing boundaries is visually labeled as sampled approximation.

Regular tetrahedron vertices:
    Li=(0,0,0)
    P=(1,0,0)
    Ge=(1/2,sqrt(3)/2,0)
    S=(1/2,sqrt(3)/6,sqrt(2/3))

position(x)=sum_i x_i*v_i. Inverse via barycentric coordinates. Use physical stoichiometric coordinates, not arbitrary positions. Tetrahedral hull cells from section 4 are rendered as actual geometry; use clipping planes/2D slice to inspect interior. At shared boundary, deduplicate internal wire edges/faces where appropriate; distinguish single-phase markers, tie-lines, tie-triangles, and four-phase regions. Chemical potential values are supporting-plane slopes under the selected reference, not measured electrochemical potentials.

Use BufferGeometry, Points / InstancedMesh, batched paths, LOD and typed buffers; no React state per point. Rendering sampling is independent of truth evaluation grid. N=200 full-field display can downsample; selected point inspector calculates exact equilibrium. Provide WebGL fallback via 2D slice + table, and keyboard/text alternative for picking.

## 9. Architecture and browser compute

    React UI / reducer / state
      -> worker scheduler
           -> reference worker (grid scan, independent)
           -> optimization workers (ask/tell + restricted oracle)
                -> thermodynamics core
                -> transport proxy
           -> visualization worker (sampling, optional)
      <- batched typed messages
      -> Three.js renderer + charts / IndexedDB

All simulation engines are pure TypeScript modules, free of DOM/React dependencies. Data flow is unidirectional; use discriminated unions for events and phase/optimizer states, readonly domain types, explicit Result errors for solver failures. Numerical operations use Float64Array, deterministic ordered sums and a documented seeded PRNG (no Math.random in the simulation). Store integer compositions as compact typed buffers; use transfer lists for large messages and do not transfer buffers that must remain available to sender. Rendering receives data, not an optimizer capability to inspect the reference.

Web Worker pool: default max(1, min(4, (navigator.hardwareConcurrency || 2)-1)), user configurable within safe caps. hardwareConcurrency is only a hint. Each run can be deterministically resumed at step boundary if serialized, otherwise MVP pause means stop scheduling/checkpoints while keeping worker state. Cancel cooperatively between steps; terminate if unresponsive. Batch progress at ~100–200 ms (UI updates throttled); support run IDs, generation IDs and stale-result rejection. Worker errors become user-visible diagnostic states. Reference exhaustive scanning can chunk/abort; use bounded memory. Heavy multi-run benchmarks run in workers only; no synchronous full scan on main thread.

Python/Unkernel: not required. [Unkernel](https://github.com/pithings/unkernel) is a Linux-on-Wasm option for later bringing Python-based scientific libraries or Linux executables into the browser without deploying a remote server. It is not a universal native backend replacement; dependency compatibility, guest resource limits, startup cost, security, binary downloads, and multithreading must be tested before adopting. Keep the future evaluator adapter asynchronous; no VM bundle in MVP.

COI: ordinary Web Workers and transferred ArrayBuffers do not require cross-origin isolation. [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) is optional when SharedArrayBuffer/Atomics or Wasm threads are actually necessary. GitHub Pages cannot normally set arbitrary response headers, so evaluate service-worker-mediated COOP/COEP, scope to project base, self-host resources, verify window.crossOriginIsolated and feature detection; retain worker/transfer fallback if isolation fails. Handle first-load reload/offline/update behavior carefully. Do not enable COI unnecessarily or assume it guarantees guest CPU multithreading in Unkernel.

## 10. Directory structure

    phase-optimization-poc/
      DESIGN.md
      README.md
      package.json
      pnpm-lock.yaml
      .node-version
      vite.config.ts
      tsconfig.json
      src/
        app/                       state/reducer, manifest, colors, download
        domain/                    composition, search domain (grid, temperature axis), rng
        thermodynamics/            lower hull, matrix, equilibrium, thermal (T + liquid), section
        property/                  scenarios, synthetic phase generator, objectives
        benchmark/                 reference, runner, statistics, summary, profile, export
        optimizers/                interface, random, sobol, greedy, sa, pt, de, ga, cmaes, pso, bo/gp, direct, mcts
        workers/                   scheduler, messages, benchmark worker, environment
        visualization/             tetrahedron geometry and scene
        components/                configuration, inspector, phase view, sections, charts, tables
        storage/                   IndexedDB
      scripts/                     scenario validation, headless benchmark, section text output
      tests/
        unit/
        integration/
        e2e/                       smoke test (built app in Chromium)
      .github/workflows/
        ci.yml
        pages.yml

Core interfaces (simplified; see src/optimizers/types.ts and src/domain/searchDomain.ts). With a temperature axis a grid point carries a fifth entry, the temperature level:

    type Composition = readonly [number, number, number, number];
    type GridPoint = readonly [number, number, number, number];
    type PhaseId = string;
    type Equilibrium = {
      gibbs: number;
      fractions: readonly { id: PhaseId; atomic: number; volume: number }[];
      chemicalPotential: Composition;
      residual: number;
    };
    type Observation = { point: GridPoint; value: number | null; failed: boolean };
    interface SearchDomain {
      readonly resolution: number;
      isValid(point: GridPoint): boolean;
      sample(rng: Rng): GridPoint;
      repair(point: Composition): GridPoint;
    }
    interface Optimizer {
      initialize(domain: SearchDomain, initial: readonly Observation[], rng: Rng, context: OptimizerContext): void;
      ask(): GridPoint;
      tell(observation: Observation): void;
    }

Domain sample/repair must never access properties. The evaluation broker enforces canonicalization, budget, duplicates, noise and logging. TruthEvaluator and reference are not dependencies of Optimizer. If ask/tell becomes asynchronous or batch-capable, use the same observation budget and declare batch size.

RunManifest schema: version, app commit, model fixture hash, scenario seed, optimizer ID+version+params, domain constraints, resolution, budget, initial design, run seed, observation noise seed policy, numeric tolerances, worker count, environment, units, timestamps. Observation log: evaluation index, proposed/evaluated point, observed score, fail/duplicate/repair flags, timings. Offline truth metrics kept separate from optimizer-visible logs. Export manifest + result JSON, per-run CSV, summary CSV, SVG/PNG plot; import validates schema version and model hash. No secrets or personal data are necessary.

## 11. Validation and acceptance criteria

Thermodynamics:
- Pure endpoints return correct elemental phase.
- A known four-corner fixture with prescribed g yields barycentric phase fractions and correct G_eq; analytical binary tie-line and ternary tie-triangle cases.
- At least 10,000 seeded feasible compositions: nonnegative fractions, sum=1, mass-balance residual <=1e-8, active phases <=4 (nondegenerate fixtures), support inequality and duality gap <=1e-8 eV/atom.
- Convexity: G_eq(tx+(1-t)y) <= tG_eq(x)+(1-t)G_eq(y) within tolerance.
- Lower facets cover the domain, shared faces have continuous G_eq, metastable phase excluded, degenerate fixture produces diagnostic.
- Cross-check selected points against independent enumeration of feasible phase subsets (sizes 1–4) or independent LP test implementation.

Domain and optimizers:
- Exact grid count, unique canonical keys, valid constraint projection and stable tie-break.
- No invalid point reaches oracle, never exceeds budget, reference optimum matches brute force, same seed and settings produce same discrete trace within documented floating-point limitations; worker count does not change single-run trace.
- Random baseline and simple convex fixtures checked; each algorithm has small deterministic tests for mutation, update rules, boundary handling, stopping, noisy repeated evaluations.
- Verify no oracle leakage from reference or visualization. Rendering does not influence random state.
- Full grid N=100, 30 seeds, 7 MVP optimizers runnable; UI stays responsive, cancellation works, failures recover. Performance targets are goals, not measured promises (on typical desktop target <100 ms input response; report real device timings).
- Mobile and desktop layouts, light/dark contrast, keyboard access, color legend, reduced-motion, WebGL fallback.
- CI: frozen lockfile install, typecheck/format/lint, unit/integration tests, production build, smoke test for project base + worker loading.

## 12. Release roadmap

Status: P0 ✅, P1 ✅, P2 — temperature slices ✅ (S7/S8, pseudo-binary T–x and isothermal sections, invariant reactions); NSGA-II/III, MAP-Elites and solid solutions open. P3 open.

P0 (MVP): repository scaffold, pure TS phase core, N=100 grid/reference solver, S0/S1/S2/S4, Random/Sobol/Greedy/**SA**/DE/GA/**BO**, single/multi-seed benchmark, 3D tetrahedron/slices, convergence plot, result export, GitHub Pages CI. SAとBOを最優先で実装し、両方の公平な比較が動作することを公開の必須条件とする。P0 done when all acceptance checks pass. 
P1: S3/S5 noise + interface proxies, CMA-ES/PSO/parallel tempering/MCTS/DIRECT, richer comparative statistics, persistence, performance profiling.
P2: multiobjective NSGA-II/III, MAP-Elites, composition-dependent solid solution G models, temperature slices; stronger physical validation.
P3: GFlowNet, WASM if profiling justifies it, optional coi-serviceworker for shared memory, optional Unkernel for Python/Linux numerical tooling.

CI/Pages: on main push and manual dispatch, Node 26 + exact pnpm12 setup, install frozen lockfile, vp check/test/build (or documented equivalent project scripts), configure-pages, upload dist artifact, deploy-pages with pages:write and id-token:write in deploy job only. Build output must be dist/ and base configured. Enable Pages source "GitHub Actions" in repository settings if needed. Expected URL after successful deployment: https://ks250206.github.io/phase-optimization-poc/ . Deployed by .github/workflows/pages.yml on every push to main.

## 13. Reference links

- Vercel design guidelines: https://vercel.com/design.md
- pnpm installation/compatibility: https://pnpm.io/installation
- Vite+ overview and environment: https://viteplus.dev/guide/ and https://viteplus.dev/guide/env
- Vite static deploy: https://vite.dev/guide/static-deploy.html
- Three.js: https://threejs.org/docs/
- Web Workers: https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API
- Unkernel (future option): https://github.com/pithings/unkernel
- coi-serviceworker (future option): https://github.com/gzuidhof/coi-serviceworker

## 14. Explicit decisions / limitations

The design is implemented (status: §12) and its acceptance checks run in CI (unit, integration and e2e smoke tests). All numeric phase fixtures, synthetic transport parameters, budgets, seed counts and default viewport dimensions are provisional engineering choices. Phase stability and objective difficulty are checked by scripts/validate-scenarios.ts and the reference results in README. No claim that any algorithm wins is made. Four-element full space and charge-neutral slice are separately evaluated. The maximum on the finite grid, not an unproven continuous optimum, is the reference. The scientific model deliberately prioritizes consistency and reproducibility over real-material accuracy. Python, Unkernel, SharedArrayBuffer and COI are deferred until a measured need arises.
