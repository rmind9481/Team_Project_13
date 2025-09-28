import pandas as pd
import numpy as np
from datetime import timedelta

# ✅ 데이터 로드
df = pd.read_csv("data/filtered_data.csv", encoding="utf-8-sig")

# ✅ 1차 증강: scale_pv 2.98g ~ 3.02g
target_df_1 = df[df["scale_pv"].between(2.98, 3.02)].copy()
synthetic_1 = target_df_1.copy()
synthetic_1["scale_pv"] += np.random.normal(loc=0, scale=0.005, size=len(synthetic_1))

# ✅ 2차 증강: scale_pv 2.99g ~ 3.01g
target_df_2 = df[df["scale_pv"].between(2.99, 3.01)].copy()
synthetic_2 = target_df_2.copy()
synthetic_2["scale_pv"] += np.random.normal(loc=0, scale=0.005, size=len(synthetic_2))

# ✅ 병합: 원본 + 증강1 + 증강2
df_augmented = pd.concat([df, synthetic_1, synthetic_2]).reset_index(drop=True)

# ✅ 저장
output_path = "data/filtered_add_data.csv"
df_augmented.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"✅ 증강 완료: {len(synthetic_1) + len(synthetic_2)}개 샘플 추가 → 총 {len(df_augmented)}개 저장됨 → {output_path}")
