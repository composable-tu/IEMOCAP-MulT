import numpy as np

def check_embedding_health(npz_path: str):
    print(f"=== 正在分析 {npz_path} ===")
    
    # 1. 加载数据
    data = np.load(npz_path, allow_pickle=True)
    X = data["embeddings"].astype(np.float32)  # 确保是标准浮点数
    texts = data["texts"]
    
    num_samples, dim = X.shape
    print(f"样本总数: {num_samples}")
    print(f"向量维度: {dim}")
    
    # 2. 基础数值检查 (检查是否有全零、NaN、极值)
    if np.isnan(X).any():
        print("❌ 警告: 向量中包含 NaN 值！")
    if np.isinf(X).any():
        print("❌ 警告: 向量中包含 Inf 无穷大值！")
        
    means = np.mean(X, axis=1)
    stds = np.std(X, axis=1)
    
    print(f"向量元素均值范围: [{means.min():.4f} 至 {means.max():.4f}]")
    print(f"向量元素标准差范围: [{stds.min():.4f} 至 {stds.max():.4f}]")
    
    # 3. 核心：计算两两余弦相似度矩阵 (Cosine Similarity Matrix)
    # 先做 L2 归一化
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    # 防御性代码：防止除以 0
    norms = np.where(norms == 0, 1e-12, norms)
    X_normalized = X / norms
    
    # 随机抽取 500 个样本计算两两相似度（全量计算 1815x1815 太大，抽样即可代表整体）
    sample_size = min(500, num_samples)
    indices = np.random.choice(num_samples, sample_size, replace=False)
    X_sample = X_normalized[indices]
    
    # 矩阵乘法得到相似度矩阵
    similarity_matrix = np.dot(X_sample, X_sample.T)
    
    # 排除掉对角线（自己和自己的相似度永远是 1）
    triu_indices = np.triu_indices_from(similarity_matrix, k=1)
    flat_similarities = similarity_matrix[triu_indices]
    
    mean_sim = np.mean(flat_similarities)
    std_sim = np.std(flat_similarities)
    min_sim = np.min(flat_similarities)
    max_sim = np.max(flat_similarities)
    
    print("\n=== 余弦相似度统计 (健康度核心指标) ===")
    print(f"平均两两相似度 (Mean Similarity): {mean_sim:.4f}")
    print(f"相似度标准差 (Std Similarity): {std_sim:.4f}")
    print(f"最不像的两句话相似度 (Min Similarity): {min_sim:.4f}")
    print(f"最像的两句话相似度 (Max Similarity): {max_sim:.4f}")
    
    # 4. 诊断结论
    print("\n=== 诊断报告 ===")
    if mean_sim > 0.95:
        print("🚨 状态: 严重坍塌 (Representation Collapse)！")
        print("   原因: 任意两句话的特征几乎完全一样。多模态大模型可能没有正确读入音视频，或者文本格式不匹配，导致模型输出了某种退化的通用背景向量。")
    elif mean_sim > 0.85:
        print("⚠️ 状态: 区分度较低 (Anisotropy 异向性明显)。")
        print("   原因: 大模型生成的向量通常会聚集在一个狭窄的锥形空间内。可以通过减去全局均值（Cenerting）来改善。")
    else:
        print("✅ 状态: 正常！向量具有良好的空间区分度，可以放心用于下游分类任务。")

    # 5. 打印相似度最高和最低的现实文本对照
    print("\n=== 抽样对照检查 ===")
    # 找出最大和最小相似度在采样矩阵中的位置
    max_idx = np.unravel_index(np.argmax(similarity_matrix - np.eye(sample_size)), similarity_matrix.shape)
    min_idx = np.unravel_index(np.argmin(similarity_matrix), similarity_matrix.shape)
    
    txt_max1 = texts[indices[max_idx[0]]]
    txt_max2 = texts[indices[max_idx[1]]]
    txt_min1 = texts[indices[min_idx[0]]]
    txt_min2 = texts[indices[min_idx[1]]]
    
    print(f"【最相似的两个句子】(相似度: {similarity_matrix[max_idx]:.4f})")
    print(f" 1: {txt_max1}")
    print(f" 2: {txt_max2}")
    print(f"【最不相似的两个句子】(相似度: {similarity_matrix[min_idx]:.4f})")
    print(f" 1: {txt_min1}")
    print(f" 2: {txt_min2}")

# 运行检查（记得修改成你实际的 npz 路径）
check_embedding_health("IEMOCAP_Vector/Session1_embeddings.npz")
