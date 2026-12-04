# -*- coding: utf-8 -*-
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

print("=== 本次对话所有后验基数对比 ===")
print()

runs = [
    ("stage7 初版融合 (LGBM+1D-CNN, 18类)",
     "e:/cmi-detect/outputs/stage7/P_blend.npy",
     "e:/cmi-detect/outputs/stage7/y.npy", 18),
    ("stage7c 冠军后验 (多分支CNN+GRU+LGBM, 18类)",
     "e:/cmi-detect/outputs/stage7c/P_ens.npy",
     "e:/cmi-detect/outputs/stage7c/y.npy", 18),
    ("stage7i 跑满版 (4种子CNN+GRU, 18类)",
     "e:/cmi-detect/outputs/stage7i/P_ens.npy",
     "e:/cmi-detect/outputs/stage7i/y.npy", 18),
    ("stage7k BFRB-only (3种子CNN, 8类专训)",
     "e:/cmi-detect/outputs/stage7k/P_ens.npy",
     "e:/cmi-detect/outputs/stage7k/y.npy", 8),
]

for name, pf, yf, nc in runs:
    P = np.load(pf)
    y = np.load(yf)
    acc = accuracy_score(y, P.argmax(1))
    hf1 = f1_score(y, P.argmax(1), average="macro")
    print(f"--- {name} ---")
    print(f"  样本数={len(y)}, 类别数={P.shape[1]}")
    print(f"  argmax acc = {acc:.4f}")
    print(f"  argmax H-F1({nc}类) = {hf1:.4f}")
    print()

# 诊断：stage7c vs stage7i 的成员组成
print("=== 诊断：stage7i(跑满) vs stage7c(冠军) 的成员对比 ===")
P7c = np.load("e:/cmi-detect/outputs/stage7c/P_ens.npy")
P7i = np.load("e:/cmi-detect/outputs/stage7i/P_ens.npy")
y = np.load("e:/cmi-detect/outputs/stage7c/y.npy")
print(f"stage7c H-F1 = {f1_score(y, P7c.argmax(1), average='macro'):.4f}")
print(f"stage7i H-F1 = {f1_score(y, P7i.argmax(1), average='macro'):.4f}")
print(f"stage7c 各成员acc:")
for m in ["Pa_lgbm", "Pb_cnn", "Pc_gru"]:
    Pm = np.load(f"e:/cmi-detect/outputs/stage7c/{m}.npy")
    print(f"  {m}: acc={accuracy_score(y, Pm.argmax(1)):.4f}")
print(f"stage7i 各成员acc:")
for m in ["mbcnn_42", "mbcnn_43", "mbcnn_44", "mbcnn_45", "grunet"]:
    Pm = np.load(f"e:/cmi-detect/outputs/stage7i/{m}.npy")
    print(f"  {m}: acc={accuracy_score(y, Pm.argmax(1)):.4f}")
