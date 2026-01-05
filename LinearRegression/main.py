import data_manager
import matplotlib.pyplot as plt
import numpy as np

# n_list = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
n_list = np.geomspace(100, 10000000, 20).astype(int).tolist() # 対数的にnを生成
times = data_manager.measure_batch(n_list)

#
# numpy 行列に変換
#

X_raw = np.array(n_list, dtype=np.float64).reshape(-1, 1)
Y_raw = np.array(times, dtype=np.float64).reshape(-1, 1)
X_poly = np.hstack([
    X_raw, 
    X_raw * np.log2(X_raw),
    X_raw**2
     ])

#
# 正規化
#
X_max = np.max(X_poly, axis=0)
Y_max = np.max(Y_raw)

X_scaled = X_poly / X_max
Y_scaled = Y_raw / Y_max

#
# 訓練用と評価用でデータを分ける
#
indices = np.random.permutation(len(n_list))

split_point = int(len(n_list) * 0.8)
train_idx = indices[:split_point]
val_idx = indices[split_point:]

# 訓練データ
X_train = X_scaled[train_idx]
Y_train = Y_scaled[train_idx]

# 評価データ（これは学習には使わず、テストにだけ使う）
X_val = X_scaled[val_idx]
Y_val = Y_scaled[val_idx]

#
# 初期値
#
learning_rate = 0.1
epochs = 2000
W = np.random.randn(3, 1)
b = np.zeros(1)
train_history = []
val_history = []

#
# 確率的勾配降下法
#
for epoch in range(epochs + 1):
    # 訓練データで予測
    y_train_pred = np.dot(X_train, W) + b
    
    # 訓練損失計算
    train_error = y_train_pred - Y_train
    train_loss = np.mean(train_error**2)
    train_history.append(train_loss)
    
    # 勾配計算（訓練データのみ使用）
    dW = np.dot(X_train.T, train_error) / len(X_train)
    db = np.mean(train_error)
    W -= learning_rate * dW
    b -= learning_rate * db
    
    # 検証データで損失を計算
    y_val_pred = np.dot(X_val, W) + b
    val_error = y_val_pred - Y_val
    val_loss = np.mean(val_error**2)
    val_history.append(val_loss)
    
    if epoch % 400 == 0:
        print(f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")

# グラフに出力

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_history, label='Train Loss')
plt.plot(val_history, label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(X_raw, Y_raw, color='red', label='Actual Data')

x_range = np.linspace(min(n_list), max(n_list), 100).reshape(-1, 1)
x_range_poly = np.hstack([x_range, x_range * np.log2(x_range), x_range**2])
x_range_scaled = x_range_poly / X_max
y_range_pred = (np.dot(x_range_scaled, W) + b) * Y_max # 元のスケールに戻す

plt.plot(x_range, y_range_pred, label='Regression Surface')
plt.xlabel("Input Size (n)")
plt.ylabel("Time (seconds)")
plt.title("Analysis")
plt.legend()

plt.tight_layout()
plt.show()

# コンソールに出力

print("\n--- 結果 ---")
print(f"w1(n) = {W[0][0]:.4f}, w2(nlogn) = {W[1][0]:.4f}, W3(n^2) = {W[2][0]:.4f}")
print(f"b =  {b[0]:.4f}")