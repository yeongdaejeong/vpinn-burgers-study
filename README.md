# VPINN Burgers study

두 인터뷰에서 2차원 벡터 Burgers 방정식의 속도장을 P3 FEM 기준해와 비교합니다. [GitHub Pages 메인 화면](https://yeongdaejeong.github.io/vpinn-burgers-study/)

| 인터뷰 | 실험 질문 | 자료 |
| --- | --- | --- |
| Interview 1 | 적분 규칙과 시험공간은 단위원의 해 오차에, 점성과 도메인은 관 안의 압축층 예측에 어떤 영향을 주는가? | [단위원 종합 보고서](https://yeongdaejeong.github.io/vpinn-burgers-study/studies/disk/index.html#interview1) · [직선관·원호관 종합 보고서](https://yeongdaejeong.github.io/vpinn-burgers-study/studies/arc_tube/reports/arc_tube_experiment_report.html#tube-overview) |
| Interview 2 | 처음 보는 외력을 주었을 때, 충분히 좋은 속도장을 얻어낼 수 있는가? | [VAE–VPINN–CN 발표 슬라이드](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/disk-forcing-slides-ko.html) · [실행 노트북](interviews/interview_2/disk-forcing-results.ipynb) |
| Interview 2 후속 · 직사각형 채널 | 처음 보는 외력이 점성층을 만들 때 어느 성분에서 언제 층이 생기며, 그 뒤의 속도장과 기울기까지 맞는가? | [21장 발표](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-slides-ko.html#question) · [영문 보고서 PDF](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-report-en.pdf) · [결과 노트북 다운로드](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-results.ipynb) · [한국어 손실 수식 해설](output/pdf/channel-vpinn-loss-guide-ko.pdf) |

## 작업 폴더 구조

```text
studies/
  disk/
  straight_tube/
  arc_tube/
    README.md
    references/
    experiments/
      gauss_time_study/
      p8_sampling/
    reports/
interviews/
  interview_1/
  interview_2/
tools/
archive/
```

[단위원](studies/disk/) · [직선관](studies/straight_tube/) · [원호관 문제 조건과 실행 순서](studies/arc_tube/README.md) · [Interview 1 제출 자료](interviews/interview_1/) · [Interview 2 제출 자료](interviews/interview_2/) · [공통 도구](tools/) · [보존 사본](archive/)

로컬 작업공간의 `vpinn-burgers-study/`는 이 저장소의 체크아웃이며 `.venv/`는 각 컴퓨터에서 생성하는 가상환경입니다.

## Interview 1 · 단위원과 관로 실험

| 종합 보고서 | 수록한 비교 |
| --- | --- |
| [단위원](https://yeongdaejeong.github.io/vpinn-burgers-study/studies/disk/index.html#interview1) | Gauss·랜덤 적분, 경계 집중, 시험 차수와 확산계수, 고정 외력 평가 기준, 제조해 질의응답 |
| [직선관·원호관](https://yeongdaejeong.github.io/vpinn-burgers-study/studies/arc_tube/reports/arc_tube_experiment_report.html#tube-overview) | 직선관의 점성 압축층과 단면, 원호관의 정상·시간 의존 P3 비교, 시험 차수 8의 네 점 배치와 시드별 결과 |

실행 노트북은 [Interview 1 제출 파일 목록](interviews/interview_1/README.md)에 모았습니다.

### 내용

기본 Gauss 적분, 적분점 개수·배치 90회 비교, 시험공간 차원·확산계수 45회 비교를 포함합니다. 각 조건은 5개 시드의 평균과 표준오차로 요약합니다. 신경망은 약형 잔차만 학습하며, P3 FEM과 강형 잔차는 독립 검증에 사용합니다.

노트북 **37절**에는 별도로 **depth 2·3·4 × width 16·32·64**, **시드 2026 하나로 고정한 9회 구조 비교**를 추가했습니다. Gauss 5,120점, epsilon 0.1, 시험 차수 18과 학습 예산을 유지하며 벡터 및 u/v 상대 L2·표본 Linf·강형 잔차, 매개변수 수, 학습 이력을 비교합니다. 이 절은 단일 시드 결과이므로 평균·표준오차를 표시하지 않습니다.

- [구조 비교 수치](studies/disk/architecture/results.csv)
- [구조 비교 그림](studies/disk/architecture/figures/overview.png)
- [u/v 성분별 비교](studies/disk/architecture/figures/components.png)
- [구조 실험 실행 코드](studies/disk/architecture_study.py): `python architecture_study.py`

기본 노트북 실행은 구조 실험의 저장된 결과만 표시합니다. 완료된 구조 실험의 모델·설정·적분점·학습 이력은 `architecture/runs/`에 있으며, 실행 코드는 설정과 코드 해시가 일치하는 결과를 재사용합니다. 시간은 세 작업을 동시에 실행한 벽시계 시간이므로 독점 실행의 속도 순위를 뜻하지 않습니다.

### 노트북 사용

저장된 출력은 GitHub에서 읽거나 노트북을 내려받아 볼 수 있습니다. 재실행하려면 저장소 전체를 내려받고 `studies/disk/`에서 Python 환경을 준비하세요.

```sh
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install numpy scipy torch matplotlib ipykernel nbformat nbclient
```

VS Code 또는 Jupyter에서 해당 환경을 커널로 선택합니다. 기본 실행은 저장된 Gauss 모델과 내장 P3 참조해를 사용합니다. `RUN_COMPARISON_EXPERIMENTS=False`를 유지하면 배치 실험을 재학습하지 않습니다. 참조해 재계산은 별도 MATLAB 설정이 필요합니다. 확산계수 확장 코드는 `degree_epsilon/`에 있습니다.

### HTML 구성

HTML의 그림·CSS·JavaScript·CSV와 노트북에 필요한 모델·참조 파일을 함께 포함합니다. `field_cases/`는 기존 201×201 시각화 데이터를 조건별로 나눈 파일입니다. 선택한 조건만 불러오며 수치값은 원본과 같습니다. 로컬에서는 `python -m http.server 8000`으로 열 수 있습니다.

### 출처와 범위

참고 노트북은 `Vector_Burgers2D_VPINN_Sine_KO.ipynb`이며 출처와 변경 내역은 [provenance.json](studies/disk/provenance.json)에 있습니다. 실험 사본의 수식·코드·출력을 보존했으며 공개본에서 로컬 컴퓨터 경로만 치환했습니다. 별도의 이용허락을 가정하는 라이선스는 추가하지 않았습니다.

작은 학습 손실은 연속 PDE 정확도의 보장이 아닙니다. P3 참조해도 수치해이며, 표본 최대 오차와 표준오차는 엄밀한 PDE 오차 상한이 아닙니다.

### 원호관 점성 Burgers 추가 실험

[출력이 포함된 노트북](studies/arc_tube/experiments/p8_sampling/p8_sampling.ipynb) · [시드별 통계](studies/arc_tube/experiments/p8_sampling/replication/sensitivity_summary.csv)

네 적분점 배치와 열 개 시드에서 P3 참고해 대비 벡터해의 표본 최대오차를 비교합니다.

## Interview 2 · 처음 보는 외력의 속도장 예측

단위원판에서 정지한 유체에 수평 외력과 높이에 따라 달라지는 수직 외력을 가합니다. 속도 풀이기는 9개 외력 조합에서 학습합니다. 두 힘의 세기를 훈련 범위 안에서 새로 조합한 25개 외력에 대해, 최종 시각의 두 속도 성분을 P3 유한요소 기준해와 비교했습니다. [인터랙티브 발표 슬라이드](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/disk-forcing-slides-ko.html) · [실행 결과 노트북](interviews/interview_2/disk-forcing-results.ipynb) · [12개 질문과 재실행 안내](interviews/interview_2/README.md)

### 발표에서 결과 찾기

| 탭 | 확인할 수 있는 내용 |
| --- | --- |
| 핵심 결과 · 9장 | 첫 장의 네 히트맵에서 잠재차원 1·2, KL 가중치 β, 관측 표준편차에 따른 외력 복원·속도장 오차를 비교합니다. 이어지는 장에서 공간 근사, 시간 수렴, 센서 잡음, 계산 비용, PINNsFormer 결과를 살펴봅니다. |
| 학습 결과 · 12장 | 원본 질문 6개와 추가 질문 6개를 한 장씩 넘기며, 질문별 세부 자료에서 필터·표·그림을 선택합니다. |
| 원판·단면 | 외력, 시드, 시각, 속도 성분을 선택합니다. 원판의 기준장·예측장·오차를 보고 수직 단면을 이동해 오차가 집중되는 위치를 찾습니다. |
| 문제 검증 · 13장 | 문제 설정과 P3 기준해의 메시·시간 세분 검산부터 초기 경계층의 Crank–Nicolson(CN)·Backward Euler(BE) 비교까지 이어집니다. |
| 전체 수치 | 조건과 시드별 기록을 검색하고 표 안에서 스크롤합니다. 검색한 행을 CSV로 저장할 수 있습니다. |

### 결과를 읽는 기준

- **새 외력에서의 속도장 정확도.** 25개 미학습 조합에서 최종 속도장의 평균 P3 상대오차는 직접 계수 입력 **1.52%**, PCA **2.12%**, VAE **2.23%**였습니다. 세 입력은 같은 조건부 VPINN 예산에서 비교했습니다. 별도의 공간–시간 학습 실험에서는 tanh PINN이 **2.52%**, PINNsFormer가 **3.01%**였습니다.
- **외력 복원과 PDE 풀이.** 축소 예산 실험에서 잠재차원을 1에서 2로 늘리자 외력 복원 오차는 **11.40% → 2.05%**, 최종 속도장 오차는 **12.93% → 11.48%**로 줄었습니다. 별도의 통제 실험에서 시험공간과 적분점을 고정하고 단계별 최적화를 늘리자 속도장 오차가 **10.96% → 4.42%**로 줄었습니다.
- **시간 정확도.** 매끄러운 제조해의 P3–CN 대조 실험에서는 시간 간격을 절반으로 줄일 때 오차가 약 4분의 1이 됐습니다. 원래 문제에서 조건부 VPINN–CN의 10·20·40단계 최종 오차는 **4.42%, 4.17%, 4.33%**였습니다. 이 값에는 신경망의 공간 근사와 단계별 풀이 오차도 들어갑니다.

### 후속 실험 · 직사각형 채널의 점성층

원판 실험에서 물었던 외력 일반화 문제를, 처음에는 매끄럽다가 내부에 얇은 점성층이 생기는 채널로 확장했습니다. 모델은 65개 지점의 외력 두 성분을 입력받아 수평·수직 속도를 예측합니다. 완만한 외력은 오경보를, 한 성분에만 층이 생기는 두 외력은 성분 구별을, 두 층이 생기는 외력은 동시 복원을 시험합니다. [채널 도식과 입력](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-slides-ko.html#channel-system) · [관측량과 성공 기준](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-slides-ko.html#observation-targets)

다섯 시드에서 Presence는 P3가 층을 검출한 20건 중 19건의 최초 출력 시각을 맞혔습니다. 그러나 최종 벡터 속도장의 평균 상대 L² 오차는 17.55%, 기울기를 보는 H¹ 반노름 오차는 63.50%였습니다. 보고서 15쪽은 발생 시각과 네 노름을 함께 보여주고, 18쪽은 중심선 밖으로 관측선을 옮겼을 때 드러나는 오차를 보여줍니다. [발생 시각과 네 노름](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-report-en.pdf#page=15) · [속도 단면 비교](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/channel-viscous-layer-report-en.pdf#page=18) · [발표 자료와 실험별 안내](interviews/interview_2/README.md#직사각형-채널의-점성층-예측)
