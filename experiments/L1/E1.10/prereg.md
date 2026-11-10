# E1.10 — 사전 등록: 같은 단일 쌍에 대한 회귀형 목표(조건부 flow matching) 대조

- 작성 2026-11-10 · 실험 엔지니어 Claude · 승인 Chan Lee (D26, 2026-11-10 “너가 권하는 방향대로 할게 그리고 실험 다시 재개해”)
- 이 파일과 `experiment.yaml`은 첫 run(smoke 포함) 전에 커밋하고 이후 수정하지 않는다(CLAUDE.md §2.9).

## 근거와 주장 (D26)

plan의 C1(“생성기가 가까운 c를 구분하지 못하면 single positive는 조건부 평균으로 붕괴한다”)은 L1에서 지지됐고(E1.2 PASS),
E1.4c는 해상도를 올리면 single이 암기 쪽으로 옮겨 갈 뿐 분포는 여전히 0임을 보였다. D26은 이를
“positive가 하나면 drifting의 회귀 목표가 ε와 무관해 조건마다 점 질량이 된다”는 구조적 퇴화로 다시 서술한다.

같은 단일 쌍 데이터로 학습하는 조건부 flow matching은 회귀 입력 $x_t$가 목표 $x_1$에 대한 정보를 담는다
(Geissler et al., 2026, arXiv 2609.26435가 drifting과 대비해 지적한 점). 생성기가 c에 대해 매끄러우면 최적 속도장
$\mathbb E[x_1 - x_0 \mid x_t, t, c]$는 이웃 조건의 positive를 $x_t$에 따라 다르게 가중하는 사후 평균이 되어 혼합 분포를 낸다.
그러나 무한 용량에서는 이 목표의 최적해도 $\delta_{y_i}$(암기)다. 따라서 flow matching이 붕괴하지 않는 것은 c에 대한 매끄러움에 기댄다.

## 예측

1. flow matching(raw c, δ = 0)은 단일 쌍만으로도 붕괴하지 않는다: held-out 분산비 tr Σ_q / tr Σ_p ≥ 0.5(= MCI ≤ 0.5),
   mode coverage ≥ 0.9.
2. flow matching의 held-out W2는 one-positive drifting(single)보다 낮다.
3. c를 Fourier feature(s = 64, E1.4c와 같은 손잡이)로 주면 flow matching도 자기 positive 쪽으로 이동한다
   (학습 조건 표본 평균과 자기 positive의 거리가 줄어든다).

## 반증 기준

- 예측 1: MCI > 0.7 또는 mode coverage < 0.7이면 FAIL(flow matching도 단일 쌍에서 붕괴). 그 사이는 INCONCLUSIVE.
- 예측 2: single − fm의 paired 차이 CI가 0 미만이면 FAIL, 0을 포함하면 INCONCLUSIVE.
- 예측 3: fm − fm_s64의 `own_positive_dist_train` paired 차이 CI가 0 미만이면 FAIL, 0을 포함하면 INCONCLUSIVE.

## 설정

- 데이터·평가·통계: B0 L1(E1.4c와 같음). δ = 0. seed {0,…,4}, 95% bootstrap CI(10,000), paired.
- drifting arm(AffD, single, drifting): B0 레시피 그대로(Adam lr 1e-3, 20,000 스텝, 조건 8 × 생성 64, EMA 0.999).
- **flow matching(D26):** 속도장은 drifting 생성기와 같은 MLP(SiLU, 256 × 3, 조건 경로 64)에 ε 자리로 $[x_t, t]$를 넣는다.
  경로는 Lipman et al.(2023)의 OT 경로(σ_min = 1e-4)로, Lucid 구현에 위임하고 비트 단위로 같음을 테스트했다.
  각 조건의 단일 positive $x_1$에 대해 64개의 $x_0 = \epsilon_{1:2}$와 $t \sim U(0,1)$, 같은 batch 구성(조건 8 × 64), 같은 optimizer,
  lr, 스텝 수, EMA. 샘플링은 Euler 100 스텝, 시작점은 평가 ε의 첫 두 좌표(모든 arm이 같은 ε을 받는다).
- 하이퍼파라미터는 drifting용으로 G4c에서 정한 값을 그대로 쓴다. flow matching용으로 따로 튜닝하지 않는다(CLAUDE.md §2.8).

## arm

AffD(reference), single, fm, fm_s64(fm 대비 Fourier scale 64), drifting(baseline, D11). 5 arm × 5 seed = 25 run.

## 판정 규칙 (`experiment.yaml`의 `judge:`; 가장 나쁜 검사가 전체 판정)

1. `band` fm:mci_heldout — 평균 ≤ 0.5 PASS, > 0.7 FAIL, 그 사이 INCONCLUSIVE.
2. `band` fm:mode_coverage_heldout — 평균 ≥ 0.9 PASS, < 0.7 FAIL, 그 사이 INCONCLUSIVE.
3. `paired` w2_heldout single − fm > 0.
4. `paired` own_positive_dist_train fm − fm_s64 > 0.

fm과 AffD의 비교는 판정하지 않고 보고한다(예측 없음).

## 알려진 위험

- flow matching은 drifting용 lr로 학습한다. 최적 lr이 아니면 fm의 W2가 실제보다 나쁘게 나올 수 있다(그래도 예측 1–2의 방향은 유지될 것으로 본다).
- Euler 100 스텝의 이산화 오차가 분포를 약간 흐릴 수 있다.
- 20,000 스텝으로는 fm_s64가 자기 positive에 충분히 다가가지 못할 수 있다(E1.4c의 single은 다가갔다).
