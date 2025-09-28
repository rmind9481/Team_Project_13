import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
import koreanize_matplotlib



# 📥 2. 데이터 로드
print("📥 데이터 로딩 중...")
df = pd.read_csv("data/filtered_add_data.csv", encoding="utf-8-sig")

# E_scr_pv                  : 0.0469
# E_scr_sv                  : 0.0450
# is_imputed                : 0.0171
# s_temp_sv                 : 0.0000
# n_temp_sv                 : 0.0000
# c_temp_sv                 : 0.0000
# train.py와 동일한 feature 구성
drop_cols = ["time","scale_pv","s_temp_sv","n_temp_sv","c_temp_sv","k_rpm_sv","E_scr_pv","E_scr_sv","is_imputed"]
final_features = df.drop(columns=drop_cols).columns.tolist()

# 📊 3. X, y 분리
X = df[final_features].astype(float).round(2)
y = df["scale_pv"].astype(float)

# ⚖️ 4. 정규화
#print("⚖️  MinMaxScaler()정규화 중...")
#scaler =  MinMaxScaler()

print("⚖️  StandardScaler()정규화 중...")
scaler =  StandardScaler()
# 저장
joblib.dump(scaler, "models/scaler.pkl")
#X_scaled = scaler.fit_transform(X)
#X_scaled = scaler.fit_transform(X)

# 🔀 5. 학습/검증 분할
print("🔀 학습/검증 데이터 분할 중...")
# X_train, X_test, y_train, y_test = train_test_split(
#     X_scaled, y, test_size=0.2, random_state=128
# )

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=12
)


# 📂 6. 하이퍼파라미터 로딩
print("📂 best_params.yaml 로드 중...")
with open("best_params.yaml", "r") as f:
    best_params = yaml.safe_load(f)

print("✅ 불러온 하이퍼파라미터:")
for k, v in best_params.items():
    print(f"  - {k}: {v}")

# 🧠 7. 모델 정의 및 학습
model_name = "RandomForest"
model = RandomForestRegressor(**best_params, random_state=12, n_jobs=-1)

print(f"\n🚀 {model_name} 학습 시작...")
model.fit(X_train, y_train)

# 📈 8. 예측 및 평가
y_pred = model.predict(X_test)
y_pred = np.round(y_pred, 2)
y_true = np.round(y_test.values, 2)

r2 = r2_score(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)

# 💾 9. 모델 저장
today = datetime.now().strftime("%Y%m%d")
filename = f"{today}_{model_name}_r2_{r2:.4f}_rmse_{rmse:.4f}.pkl"
os.makedirs("models", exist_ok=True)
joblib.dump(model, os.path.join("models", filename))

print(f"💾 모델 저장 완료 → models/{filename}")
print(f"📊 R²: {r2:.4f}, RMSE: {rmse:.4f}, MSE: {mse:.4f}")
print("예측 결과 (실제값 → 예측값):")
for t, p in zip(y_true[:10], y_pred[:10]):
    print(f"  {t:.2f} → {p:.2f}")

# 📊 10. 시각화
# 예측 vs 실제
plt.figure(figsize=(8, 6))
plt.scatter(y_true, y_pred, alpha=0.3, edgecolors='k')
plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--', label='Perfect Prediction')
plt.xlabel("실제값 (scale_pv)")
plt.ylabel("예측값 (scale_pv)")
plt.title("예측 vs 실제 중량 (RandomForest)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("prediction_vs_actual_rf.png")
plt.show()

# 예측 오차 분포
errors = y_pred - y_true
plt.figure(figsize=(8, 4))
sns.histplot(errors, bins=50, kde=True, color='coral')
plt.title("예측 오차 분포 (예측값 - 실제값)")
plt.xlabel("오차 (g)")
plt.ylabel("빈도")
plt.grid(True)
plt.tight_layout()
plt.savefig("prediction_error_distribution_rf.png")
plt.show()

# 잔차 분석
plt.figure(figsize=(8, 4))
plt.scatter(y_true, errors, alpha=0.3, color='gray')
plt.axhline(0, color='red', linestyle='--')
plt.title("잔차 분석 (실제값 vs 예측 오차)")
plt.xlabel("실제 중량 (g)")
plt.ylabel("예측 오차 (g)")
plt.grid(True)
plt.tight_layout()
plt.savefig("residual_vs_true_rf.png")
plt.show()

# 분포 비교
plt.figure(figsize=(8, 4))
sns.kdeplot(y_true, label="실제", fill=True)
sns.kdeplot(y_pred, label="예측", fill=True)
plt.title("예측값 vs 실제값 분포")
plt.xlabel("중량 (g)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("distribution_compare_rf.png")
plt.show()

# 🎯 중요도 추출
importances = model.feature_importances_
features = X.columns

# 📟 ✅ 터미널 출력
print("\n🎯 [Feature Importance Ranking]")
sorted_idx = importances.argsort()[::-1]
for i in sorted_idx:
    print(f"{features[i]:<25} : {importances[i]:.4f}")

# 📊 시각화
plt.figure(figsize=(10, 6))
sns.barplot(x=importances[sorted_idx], y=features[sorted_idx])
plt.title("🎯 Feature Importance")
plt.xlabel("중요도")
plt.ylabel("컬럼명")
plt.tight_layout()
plt.show()

# 결과 저장
results = [{
    "model": model_name,
    "r2": r2,
    "rmse": rmse,
    "mse": mse,
    "model_file": filename
}]



# 📄 11. 결과 CSV 저장
results = [{
    "model": model_name,
    "r2": r2,
    "rmse": rmse,
    "mse": mse,
    "model_file": filename
}]
pd.DataFrame(results).to_csv("model_results_rf.csv", index=False, encoding="utf-8-sig")
print("✅ 전체 완료: model_results_rf.csv 저장됨")
