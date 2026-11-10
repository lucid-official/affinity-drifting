# E1.11 — 사전 등록: vicinal 통제군 — hard vicinity, pseudo-class, 결합 분포 drifting

- 작성 2026-11-10 · 실험 엔지니어 Claude · 승인 Chan Lee (D26, 2026-11-10)
- 이 파일과 `experiment.yaml`은 첫 run(smoke 포함) 전에 커밋하고 이후 수정하지 않는다(CLAUDE.md §2.9).

## plan 원문 (docs/plan.md, C2 행)

| ID | 주장 | 근거 | Level | 실패 시 |
| --- | --- | --- | --- | --- |
| C2 | 빌려오기가 mixture를 복원하며, 원인은 양성 수가 아니라 x-의존 mean-shift다 | Prop B | L1 | 기여가 데이터 증강으로 축소된다 |

## 근거 (D26)

E1.3은 C2를 K1(x-kernel 없음), K2(무작위 이웃), K3(잡음 single)로 검증했다. 선행 연구 확인 결과, 이웃 조건의 표본을 빌려 오는
추정은 CcGAN(Ding et al., ICLR 2021)의 hard·soft vicinal 추정과 같은 계열이다. 텍스트 조건 drifting에서는 캡션 k-means
pseudo-class가 soft kernel과 비슷했다는 팀원 관찰(Flickr30k, `soon/affn-drift`, 사전 등록 없음)이 있다. 조건과 샘플의 결합 분포에
drifting을 거는 방식은 Geissler et al.(2026, BTJD)이다. Gaussian kernel을 쓰면 결합 공간 kernel은 조건 kernel × 샘플 kernel로
분해되므로, 고정 bandwidth h와 h′ = h로 이 저장소의 같은 코드 경로 안에서 표현된다(BTJD 원문은 Sinkhorn field를 쓴다. 여기서는 Gaussian-kernel 판이다).

## 예측

1. 세 pooling 변형(hard vicinity, pseudo-class, 결합 분포)은 모두 single보다 held-out W2가 낮다.
2. soft 가중치 자체는 중요하지 않다: 같은 n* = 16개를 균등 가중하는 hard vicinity는 AffD와 held-out W2가 ±0.05 안에서 같다.

## 반증 기준

- 예측 1: 각 변형에서 single − 변형의 paired 차이 CI가 0 미만이면 FAIL, 0을 포함하면 INCONCLUSIVE.
- 예측 2: hard − AffD의 paired 차이 CI가 [−0.05, 0.05] 안이면 PASS, 통째로 밖이면 FAIL, 걸치면 INCONCLUSIVE.

## 설정

- B0 L1(δ = 1/16, 20,000 스텝, 조건 8 × 생성 64, Gaussian 3 스케일, 전체 필드 normalization).
- **모든 arm에 clustered batch**(E1.5와 같음: 앵커 1개 + 캡션 가중치로 뽑은 이웃 7개). 결합 분포 arm의 pooled negative(h′ = h)가
  batch 안에 이웃 조건의 샘플을 가져야 의미가 있기 때문이다. 모든 arm에 공통이므로 비교는 paired로 유지된다.
- **hard vicinity:** 각 조건의 가장 가까운 n* = 16개 조건(자기 포함)에 균등 가중치 1/16(CcGAN의 HVE에 해당, N_eff = 16).
- **pseudo-class:** ψ(c)에 k-means(K = N / n* = 625, k-means++ 초기화, data seed 고정). 같은 군집 안에서 균등 가중치.
- **fixed:** 모든 조건에 같은 h = 0.01131(E1.6의 fixed와 같은 값, N_eff 규칙 h(c)의 중앙값), h′ = 0.
- **joint(결합 분포 drifting, Gaussian-kernel 판):** fixed와 같고 h′ = h(negative도 같은 조건 kernel로 가중, 자기 제외).
- 통계: seed {0,…,4}, 95% bootstrap CI(10,000), paired.

## arm

AffD(reference), single, hard, pseudo, fixed, joint(ref fixed), drifting(baseline, D11). 7 arm × 5 seed = 35 run.

## 판정 규칙 (`experiment.yaml`의 `judge:`; 가장 나쁜 검사가 전체 판정)

1–3. `paired` w2_heldout single − {hard, pseudo, joint} > 0.
4. `paired_equiv` w2_heldout hard ≡ AffD (±0.05).

pseudo − AffD, joint − AffD, joint − fixed는 판정하지 않고 보고한다(예측 없음).

## 알려진 위험

- pseudo-class는 군집 경계 근처 조건이 한쪽으로 치우친 이웃을 빌려 bias가 생길 수 있다. 판정하지 않고 보고한다.
- clustered batch는 B0와 다르므로 AffD와 single의 절대값이 E1.3과 조금 다를 수 있다.
