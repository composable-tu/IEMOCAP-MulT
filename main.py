import numpy as np

# 加载 npz 文件
data = np.load("IEMOCAP_Vector/Session1_embeddings.npz", allow_pickle=True)

# 查看所有键
print("Keys in npz file:", data.files)

# 查看向量形状
print("\nEmbeddings shape:", data["embeddings"].shape)

# 查看标签分布
from collections import Counter
print("\nLabel distribution:")
for label, count in Counter(data["labels"]).most_common():
    print(f"  {label}: {count}")

# 查看第一个样本
print("\nFirst sample:")
print(f"  Text: {data['texts'][0]}")
print(f"  Label: {data['labels'][0]}")
print(f"  Label index: {data['label_indices'][0]}")
print(f"  Embedding (first 10 values): {data['embeddings'][0][:10]}")

# 查看标签映射
print("\nLabel mapping:", data["label_mapping"].item())