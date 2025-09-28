import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import koreanize_matplotlib

# ✅ 전처리 함수 정의
def clean_verification_data(df):
    df = df.copy()

    # 이상값 보정: k_rpm_sv 값이 1000 이상이면 10으로 나눔
    if "k_rpm_sv" in df.columns:
        df["k_rpm_sv"] = df["k_rpm_sv"].apply(lambda x: x / 10 if x >= 1000 else x)

    # 제거할 컬럼
    drop_cols = ["s_temp_sv", "n_temp_sv", "c_temp_sv","E_scr_pv", "E_scr_sv"]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")

    # 유효 범위 필터링
    df = df[(df["k_rpm_pv"] >= 100) & (df["k_rpm_pv"] <= 200)]
    for col in ["c_temp_pv", "s_temp_pv", "n_temp_pv"]:
        if col in df.columns:
            df = df[(df[col] >= 65) & (df[col] <= 73)]

    return df.reset_index(drop=True)

# ✅ 데이터 로드 및 시간 정리
df = pd.read_csv("data/raw_2023051820231018_경대기업맞춤형(2차데이터).csv", encoding="utf-8-sig")
df["time"] = pd.to_datetime(df["time"], utc=True)
df = df.sort_values("time").reset_index(drop=True)

# ✅ 중량 기준 필터링: scale_pv (1.5g 초과, 5g 이하)
df = df[(df["scale_pv"] > 1.5) & (df["scale_pv"] <= 5)].copy()

# ✅ 전처리 적용 후 X, y 동기화
df_clean = clean_verification_data(df)
X_test = df_clean[["time","scale_pv"]]
y_true = df.loc[X_test.index, "scale_pv"].astype(float)

# ✅ 정규화 (검증용 임시 정규화)
scaler = StandardScaler()
X_test_scaled = scaler.fit_transform(X_test)

# ✅ 모델 로드
model = joblib.load("models/20250528_RandomForest_r2_0.8542_rmse_0.0130.pkl")

# ✅ 예측 수행
y_pred = model.predict(X_test_scaled)

# ✅ 성능 평가
r2 = r2_score(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)

print("📈 예측 성능")
print(f"R²   : {r2:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")

# ✅ 시각화: 시계열 추세
df_result = df.loc[X_test.index].copy()
df_result["y_true"] = y_true.values
df_result["y_pred"] = y_pred

plt.figure(figsize=(14, 5))
plt.plot(df_result["time"], df_result["y_true"], label="실제 중량", marker="o", alpha=0.6)
plt.plot(df_result["time"], df_result["y_pred"], label="예측 중량", marker="x", alpha=0.6)
plt.title("실제 vs 예측 중량 추세")
plt.xlabel("시간")
plt.ylabel("중량 (g)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ✅ 시각화: 분포 비교
plt.figure(figsize=(8, 4))
sns.kdeplot(df_result["y_true"], label="실제 중량", linewidth=2)
sns.kdeplot(df_result["y_pred"], label="예측 중량", linewidth=2)
plt.axvline(2.95, color="red", linestyle="--", label="정상 범위 하한")
plt.axvline(3.30, color="red", linestyle="--", label="정상 범위 상한")
plt.title("중량 분포 비교")
plt.xlabel("중량 (g)")
plt.legend()
plt.tight_layout()
plt.show()
