"""
Generate a synthetic crop recommendation dataset.
This creates a realistic dataset matching the structure of the Kaggle Crop Recommendation Dataset.
Features: N, P, K, temperature, humidity, ph, rainfall → label (crop name)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# Define crop profiles: (N_mean, N_std, P_mean, P_std, K_mean, K_std,
#                         temp_mean, temp_std, humidity_mean, humidity_std,
#                         ph_mean, ph_std, rainfall_mean, rainfall_std, n_samples)
crop_profiles = {
    "rice":        (80, 10, 45, 8,  40, 8,  24, 2, 82, 5, 6.5, 0.4, 200, 30, 100),
    "maize":       (77, 12, 48, 9,  20, 6,  22, 2, 65, 8, 6.0, 0.5, 85,  20, 100),
    "chickpea":    (40, 8,  68, 10, 80, 10, 18, 2, 16, 4, 7.5, 0.4, 75,  15, 100),
    "kidneybeans": (20, 6,  68, 10, 19, 6,  20, 2, 21, 4, 5.7, 0.4, 105, 20, 100),
    "pigeonpeas":  (20, 5,  68, 8,  19, 6,  28, 2, 48, 6, 5.8, 0.4, 149, 20, 100),
    "mothbeans":   (21, 5,  48, 8,  20, 6,  28, 2, 53, 6, 6.9, 0.4, 51,  10, 100),
    "mungbean":    (20, 5,  48, 8,  19, 5,  29, 2, 86, 5, 6.7, 0.4, 49,  10, 100),
    "blackgram":   (40, 8,  67, 10, 19, 6,  30, 2, 65, 6, 7.0, 0.4, 68,  12, 100),
    "lentil":      (19, 5,  69, 10, 19, 5,  24, 2, 65, 6, 6.9, 0.4, 45,  10, 100),
    "pomegranate": (18, 5,  18, 5,  40, 8,  22, 2, 90, 5, 6.0, 0.4, 108, 20, 100),
    "banana":      (100,12, 82, 10, 50, 10, 27, 2, 80, 5, 5.9, 0.4, 105, 20, 100),
    "mango":       (20, 5,  27, 6,  30, 6,  31, 2, 50, 6, 5.7, 0.4, 95,  20, 100),
    "grapes":      (23, 6,  132,12, 200,15, 24, 2, 81, 5, 6.0, 0.3, 70,  15, 100),
    "watermelon":  (99, 10, 17, 5,  50, 8,  26, 2, 85, 5, 6.5, 0.4, 51,  10, 100),
    "muskmelon":   (100,10, 17, 5,  50, 8,  28, 2, 92, 5, 6.5, 0.4, 25,   8, 100),
    "apple":       (21, 5,  134,12, 200,15, 22, 2, 92, 5, 5.9, 0.3, 114, 20, 100),
    "orange":      (20, 5,  16, 5,  10, 4,  23, 2, 92, 5, 7.0, 0.4, 110, 20, 100),
    "papaya":      (49, 8,  59, 8,  50, 8,  34, 2, 92, 5, 6.7, 0.4, 145, 20, 100),
    "coconut":     (22, 5,  16, 5,  30, 6,  27, 2, 94, 5, 5.9, 0.4, 175, 25, 100),
    "cotton":      (118,12, 46, 8,  20, 6,  24, 2, 80, 5, 6.8, 0.4, 80,  15, 100),
    "jute":        (78, 10, 46, 8,  40, 8,  25, 2, 80, 5, 6.7, 0.4, 175, 25, 100),
    "coffee":      (101,10, 28, 6,  30, 6,  25, 2, 58, 6, 6.8, 0.4, 158, 25, 100),
}

rows = []
for crop, (N_m, N_s, P_m, P_s, K_m, K_s, T_m, T_s,
           H_m, H_s, pH_m, pH_s, R_m, R_s, n) in crop_profiles.items():
    N         = np.random.normal(N_m, N_s, n).clip(0, 140).astype(int)
    P         = np.random.normal(P_m, P_s, n).clip(5, 145).astype(int)
    K         = np.random.normal(K_m, K_s, n).clip(5, 205).astype(int)
    temp      = np.round(np.random.normal(T_m, T_s, n).clip(8, 44), 2)
    humidity  = np.round(np.random.normal(H_m, H_s, n).clip(14, 100), 2)
    ph        = np.round(np.random.normal(pH_m, pH_s, n).clip(3.5, 9.5), 2)
    rainfall  = np.round(np.random.normal(R_m, R_s, n).clip(20, 300), 2)
    for i in range(n):
        rows.append([N[i], P[i], K[i], temp[i], humidity[i], ph[i], rainfall[i], crop])

df = pd.DataFrame(rows, columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("crop_recommendation/data/Crop_recommendation.csv", index=False)
print(f"Dataset created: {len(df)} rows, {df['label'].nunique()} crops")
print(df.head())
