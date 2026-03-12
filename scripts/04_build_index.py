# scripts/04_build_index.py
# 构建 FAISS 向量索引
import json
import numpy as np
import faiss
from pathlib import Path

INDEX_DIR = Path("index")


def build_index():
    features_path = INDEX_DIR / "features.npy"
    meta_path     = INDEX_DIR / "meta.json"

    if not features_path.exists():
        print(f"错误：特征文件不存在 {features_path}")
        print("请先运行 python scripts/03_extract_features.py")
        return

    features = np.load(features_path).astype(np.float32)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    N, dim = features.shape
    print(f"构建 FAISS 索引...")
    print(f"  向量数量: {N}")
    print(f"  向量维度: {dim}")

    # 特征已 L2 归一化，使用内积等价余弦相似度
    if N > 50000:
        # 大规模：IVF 索引
        nlist = min(256, N // 10)
        print(f"  使用 IVFFlat 索引 (nlist={nlist})")
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(features)
    else:
        # 小规模：精确检索
        print(f"  使用 IndexFlatIP 精确索引")
        index = faiss.IndexFlatIP(dim)

    index.add(features)

    index_path = INDEX_DIR / "flower.index"
    faiss.write_index(index, str(index_path))

    print()
    print(f"索引构建完成！")
    print(f"  索引向量数: {index.ntotal}")
    print(f"  索引文件:   {index_path.resolve()}")
    print(f"  类别列表:   {list(meta['label_map'].keys())}")


if __name__ == "__main__":
    build_index()
