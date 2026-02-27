import numpy as np
import pandas as pd

# Simulate Faulty Steel Plates dataset (1941 rows, 27 features + 7 fault types)
np.random.seed(42)
n = 1941
fault_cols = ['Pastry','Z_Scratch','K_Scatch','Stains','Dirtiness','Bumps','Other_Faults']
feature_cols = [f'Feature_{i}' for i in range(1, 28)]

feat_data = np.random.randn(n, 27) * 100
fault_data = np.eye(7)[np.random.randint(0, 7, n)]  # one-hot faults

df = pd.DataFrame(feat_data, columns=feature_cols)
df[fault_cols] = pd.DataFrame(fault_data, columns=fault_cols)

# --- Pandas Operations ---
print("Shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("\nFault Distribution:\n", df[fault_cols].sum())
df['Fault_Type'] = df[fault_cols].idxmax(axis=1)
print("\nFault Label Sample:\n", df['Fault_Type'].value_counts())

# --- NumPy Operations ---
data = df[feature_cols].values
print("\nMean (first 5 features):", np.mean(data, axis=0)[:5].round(2))
print("Std  (first 5 features):", np.std(data, axis=0)[:5].round(2))
print("Global Min/Max:", np.min(data).round(2), np.max(data).round(2))

normalized = (data - np.min(data, axis=0)) / (np.ptp(data, axis=0) + 1e-9)
print("Normalized Min/Max:", normalized.min().round(4), normalized.max().round(4))

cov_matrix = np.cov(data.T)
eigenvalues = np.linalg.eig(cov_matrix)[0].real
top3 = np.sort(eigenvalues)[::-1][:3]
print("Top 3 Eigenvalues:", top3.round(2))
print("Variance Explained:", round(top3.sum() / eigenvalues.sum() * 100, 2), "%")
