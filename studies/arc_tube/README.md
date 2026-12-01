# 원호관 벡터 Burgers 실험

반지름 4, 폭 1인 원호관에서 중심선 각도가 135°에서 45°로 변합니다. 정상해와 시간 의존 해를 곡선 삼각형 P3 FEM으로 비교합니다. 물리 조건과 경계값은 [계산 커널](experiments/gauss_time_study/kernel.py), 초기 속도와 적분 규칙은 [실험 엔진](experiments/gauss_time_study/engine.py)에 있습니다.

## 실험과 실행 순서

1. [references](references/)에서 점성별 P3 해와 메시·시간 세분 기록을 확인합니다. 대표 메시의 배열과 검증 JSON을 수록했습니다. 더 미세한 시간 이력은 엔진이 필요한 해상도로 다시 계산합니다.
2. [gauss_time_study](experiments/gauss_time_study/)에서 VPINN과 PINN의 점성·시험공간·반복 예산을 비교합니다. 이 폴더에서 `python run_all.py`로 학습과 평가를 실행합니다. 저장된 [결과표](experiments/gauss_time_study/results.csv)도 확인할 수 있습니다.
3. [p8_sampling](experiments/p8_sampling/)에서 차수 8을 고정하고 같은 시드 2026–2035로 네 배치를 비교합니다. 이 폴더에서 `python run.py`로 앞의 다섯 시드, `python replication/retrain.py`로 뒤의 다섯 시드를 계산합니다. 저장된 평가로 보고서만 갱신하려면 `python report.py`를 실행합니다.
4. [직선관·원호관 종합 보고서](reports/arc_tube_experiment_report.html#tube-overview)에서 직선관 단면, 원호관 P3 검증, p8 배치 실험 결과를 확인합니다. [원호관 종합 노트북](reports/curved_tube_riemann_p3.ipynb)에 실행 출력이 있습니다.
