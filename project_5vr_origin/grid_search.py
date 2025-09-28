import yaml
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os

def perform_grid_search(X, y, cv=3, scoring="r2", verbose=1, save_path="best_params.yaml"):
    param_grid = {
        "n_estimators": [100, 200, 300, 400,500],
        "max_depth": [30, 50, 100,150],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"]
    }

    rf = RandomForestRegressor(random_state=128, n_jobs=2)
    grid_search = GridSearchCV(rf, param_grid, cv=cv, scoring=scoring, verbose=verbose, n_jobs=2)
    grid_search.fit(X, y)

    best_params = grid_search.best_params_

    print("\n✅ 최적 하이퍼파라미터:")
    for k, v in best_params.items():
        print(f"  - {k}: {v}")
    print(f"📈 최고 점수 ({scoring}): {grid_search.best_score_:.4f}")

    # ✅ YAML 저장
    with open(save_path, "w") as f:
        yaml.dump(best_params, f, default_flow_style=False, allow_unicode=True)
    print(f"📄 저장 완료: {save_path}")

    # ✅ 전체 결과 저장 (선택)
    results_df = pd.DataFrame(grid_search.cv_results_)
    results_df.to_csv("grid_search_results.csv", index=False, encoding="utf-8-sig")
    print("📝 전체 결과 저장 완료: grid_search_results.csv")

    return grid_search.best_estimator_, best_params

# ✅ 단독 실행
if __name__ == "__main__":
    print("📥 데이터 로딩 중...")
    df = pd.read_csv("data/filtered_add_data.csv", encoding="utf-8-sig")

    # ✅ train.py와 동일한 feature 구성
    drop_cols = ["time","scale_pv","s_temp_sv","n_temp_sv","c_temp_sv","E_scr_pv","E_scr_sv","is_imputed"]
    final_features = df.drop(columns=drop_cols).columns.tolist()
    X = df[final_features].astype(float).round(2)
    y = df["scale_pv"].astype(float)

    # ✅ StandardScaler 동일 적용
    print("⚖️ MinMaxScaler() 정규화 중...")
    #scaler =  MinMaxScaler()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ✅ Grid Search 실행
    print("🚀 그리드 서치 실행 중...")
    perform_grid_search(X_scaled, y)