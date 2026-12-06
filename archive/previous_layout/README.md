# VPINN Burgers study

두 인터뷰에서 2차원 벡터 Burgers 방정식의 속도장을 P3 FEM 기준해와 비교합니다. [GitHub Pages 메인 화면](https://yeongdaejeong.github.io/vpinn-burgers-study/)

| 인터뷰 | 실험 질문 | 자료 |
| --- | --- | --- |
| Interview 1 | 단위원과 원호관에서 적분점 배치와 시험공간이 VPINN의 정확도에 어떤 영향을 주는가? | [단위원 보고서](https://yeongdaejeong.github.io/vpinn-burgers-study/VPINN_sampling_study_20261118/index.html#interview1) · [원호관 보고서](https://yeongdaejeong.github.io/vpinn-burgers-study/curved_tube_p3_vpinn/arc_tube_experiment_report.html) · [단위원 노트북](VPINN_sampling_study_20261118/VPINN_sampling_study.ipynb) |
| Interview 2 | 시간 의존 단위원에서 외력 표현과 CN 단계별 학습이 속도장 오차에 어떤 영향을 주는가? | [VAE–VPINN–CN 발표 슬라이드](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/disk-forcing-slides-ko.html) · [실행 노트북](../../interviews/interview_2/disk-forcing-results.ipynb) |

## 작업 폴더 구조

| 인터뷰 | 공개 작업 폴더 | 내용 |
| --- | --- | --- |
| Interview 1 | [VPINN_sampling_study_20261118/](VPINN_sampling_study_20261118/) | 단위원 실험 노트북, 계산 코드, 모델과 결과표 |
| Interview 1 | [curved_tube_p3_vpinn/](curved_tube_p3_vpinn/) | 원호관 정상·시간 의존 실험의 종합 노트북과 보고서 |
| Interview 1 | [studies/arc_tube/p8_sampling/](studies/arc_tube/p8_sampling/) | 원호관 적분점 배치 실험과 반복 시드 결과 |
| Interview 2 | [interview2/pinnsformer/](interview2/pinnsformer/) | 시간 의존 단위원의 VAE–VPINN–CN 및 PINNsFormer 비교 |

기존에 공유한 보고서·노트북 주소는 호환용으로 유지합니다. 최신 작업 파일은 위 폴더에서 확인할 수 있습니다.

## Interview 1 · 단위원과 원호관 VPINN

### HTML 결과 바로가기

- [원호관 종합 보고서 · 정상 및 시간 의존 VPINN·PINN과 P3 비교](https://yeongdaejeong.github.io/vpinn-burgers-study/curved_tube_p3_vpinn/arc_tube_experiment_report.html)
- [원호관 적분점 배치 · 전체 10개 및 2034 제외 9개 시드](https://yeongdaejeong.github.io/vpinn-burgers-study/studies/arc_tube/p8_sampling/p8_sampling.html)
- [단위원 종합 보고서 · VPINN 실험](https://yeongdaejeong.github.io/vpinn-burgers-study/VPINN_sampling_study_20261118/index.html)
- [단위원 · Gauss와 랜덤 적분 비교](https://yeongdaejeong.github.io/vpinn-burgers-study/VPINN_sampling_study_20261118/gauss_comparison.html)
- [단위원 · Gauss 경계 집중 배치 비교](https://yeongdaejeong.github.io/vpinn-burgers-study/VPINN_sampling_study_20261118/boundary_gauss_comparison.html)
- [단위원 · 시험 차수와 확산계수 결과표](https://yeongdaejeong.github.io/vpinn-burgers-study/VPINN_sampling_study_20261118/degree_epsilon/report_tables.html)
- [단위원 · 원본 실험 질의응답](https://yeongdaejeong.github.io/vpinn-burgers-study/VPINN_sampling_study_20261118/qa_original.html)

[원호관 종합 노트북](curved_tube_p3_vpinn/curved_tube_riemann_p3.ipynb) · [원호관 배치 실험 노트북](studies/arc_tube/p8_sampling/p8_sampling.ipynb)

### 내용

기본 Gauss 적분, 적분점 개수·배치 90회 비교, 시험공간 차원·확산계수 45회 비교를 포함합니다. 각 조건은 5개 시드의 평균과 표준오차로 요약합니다. 신경망은 약형 잔차만 학습하며, P3 FEM과 강형 잔차는 독립 검증에 사용합니다.

노트북 **37절**에는 별도로 **depth 2·3·4 × width 16·32·64**, **시드 2026 하나로 고정한 9회 구조 비교**를 추가했습니다. Gauss 5,120점, epsilon 0.1, 시험 차수 18과 학습 예산을 유지하며 벡터 및 u/v 상대 L2·표본 Linf·강형 잔차, 매개변수 수, 학습 이력을 비교합니다. 이 절은 단일 시드 결과이므로 평균·표준오차를 표시하지 않습니다.

- [구조 비교 수치](VPINN_sampling_study_20261118/architecture/results.csv)
- [구조 비교 그림](VPINN_sampling_study_20261118/architecture/figures/overview.png)
- [u/v 성분별 비교](VPINN_sampling_study_20261118/architecture/figures/components.png)
- [구조 실험 실행 코드](VPINN_sampling_study_20261118/architecture_study.py): `python architecture_study.py`

기본 노트북 실행은 구조 실험의 저장된 결과만 표시합니다. 완료된 구조 실험의 모델·설정·적분점·학습 이력은 `architecture/runs/`에 있으며, 실행 코드는 설정과 코드 해시가 일치하는 결과를 재사용합니다. 시간은 세 작업을 동시에 실행한 벽시계 시간이므로 독점 실행의 속도 순위를 뜻하지 않습니다.

### 노트북 사용

저장된 출력은 GitHub에서 읽거나 노트북을 내려받아 볼 수 있습니다. 재실행하려면 저장소 전체를 내려받고 `VPINN_sampling_study_20261118/`에서 Python 환경을 준비하세요.

```sh
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install numpy scipy torch matplotlib ipykernel nbformat nbclient
```

VS Code 또는 Jupyter에서 해당 환경을 커널로 선택합니다. 기본 실행은 저장된 Gauss 모델과 내장 P3 참조해를 사용합니다. `RUN_COMPARISON_EXPERIMENTS=False`를 유지하면 배치 실험을 재학습하지 않습니다. 참조해 재계산은 별도 MATLAB 설정이 필요합니다. 확산계수 확장 코드는 `degree_epsilon/`에 있습니다.

### HTML 구성

HTML의 그림·CSS·JavaScript·CSV와 노트북에 필요한 모델·참조 파일을 함께 포함합니다. `field_cases/`는 기존 201×201 시각화 데이터를 조건별로 나눈 파일입니다. 선택한 조건만 불러오며 수치값은 원본과 같습니다. 로컬에서는 `python -m http.server 8000`으로 열 수 있습니다.

### 출처와 범위

참고 노트북은 `Vector_Burgers2D_VPINN_Sine_KO.ipynb`이며 출처와 변경 내역은 [provenance.json](VPINN_sampling_study_20261118/provenance.json)에 있습니다. 실험 사본의 수식·코드·출력을 보존했으며 공개본에서 로컬 컴퓨터 경로만 치환했습니다. 별도의 이용허락을 가정하는 라이선스는 추가하지 않았습니다.

작은 학습 손실은 연속 PDE 정확도의 보장이 아닙니다. P3 참조해도 수치해이며, 표본 최대 오차와 표준오차는 엄밀한 PDE 오차 상한이 아닙니다.

### 원호관 점성 Burgers 추가 실험

[HTML 보고서](https://yeongdaejeong.github.io/vpinn-burgers-study/studies/arc_tube/p8_sampling/p8_sampling.html) · [출력이 포함된 노트북](studies/arc_tube/p8_sampling/p8_sampling.ipynb) · [시드별 통계](studies/arc_tube/p8_sampling/replication/sensitivity_summary.csv)

네 적분점 배치와 열 개 시드에서 P3 참고해 대비 벡터해의 표본 최대오차를 비교합니다.

## Interview 2 · 시간 의존 단위원 VAE–VPINN–CN

[실행 출력이 포함된 통합 노트북](../../interviews/interview_2/disk-forcing-results.ipynb) · [발표 슬라이드](https://yeongdaejeong.github.io/vpinn-burgers-study/interviews/interview_2/disk-forcing-slides-ko.html)

단위원에서 정지 초기조건과 영 경계조건을 갖는 2차원 벡터 Burgers 방정식을 풀고, 같은 외력과 시각에서 P3 FEM 기준해와 비교합니다. 발표의 **학습 결과**에는 원본 여섯 질문과 추가 여섯 질문이 있습니다. **원판·단면**에서는 외력, 시드, 시각, 속도 성분과 단면 위치를 바꿔 기준해와 예측을 겹쳐 볼 수 있습니다.

같은 조건부 VPINN을 학습한 세 시드에서 미학습 외력 25개의 최종 상대오차는 직접 계수 1.52%, PCA 2.12%, VAE 2.23%였습니다. PINNsFormer는 같은 원판 문제에서 3.01%였으며, 조건부 VPINN과 입력 방식 및 학습 예산이 다릅니다.

노트북을 내려받아 Jupyter에서 열면 표와 그림을 볼 수 있습니다. 마지막 셀의 기본값 `RUN = set()`은 내장 파일을 검증합니다. 계산을 반복하려면 노트북 마지막 절의 실행 목록에서 원하는 실험을 선택합니다.
