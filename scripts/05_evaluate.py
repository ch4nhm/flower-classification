# scripts/05_evaluate.py
# 评估模型准确率（使用未增强原始图片，留出 20% 测试集）
import json
import numpy as np
import faiss
from pathlib import Path
from PIL import Image
import torch
import open_clip
from collections import Counter
from tqdm import tqdm

TEST_DIR   = Path("data/flowers/flower_photos")  # 原始图片（未增强）
INDEX_DIR  = Path("index")
TOP_K      = 7
TEST_RATIO = 0.2


def evaluate():
    meta_path = INDEX_DIR / "meta.json"
    if not meta_path.exists():
        print("错误：索引文件不存在，请先运行 04_build_index.py")
        return

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    id2label   = {int(k): v for k, v in meta["id2label"].items()}
    label_map  = meta["label_map"]
    labels_arr = np.load(INDEX_DIR / "labels.npy")
    index      = faiss.read_index(str(INDEX_DIR / "flower.index"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print(f"加载 CLIP 模型...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        meta["model_name"], pretrained=meta["pretrained"]
    )
    model = model.to(device).eval()
    print(f"模型加载完成\n")

    if not TEST_DIR.exists():
        print(f"错误：测试目录不存在 {TEST_DIR}")
        return

    results = {}
    all_correct, all_total = 0, 0

    for cat_name, label_idx in label_map.items():
        cat_path = TEST_DIR / cat_name
        if not cat_path.exists():
            continue

        images = sorted(
            list(cat_path.glob("*.jpg")) +
            list(cat_path.glob("*.jpeg")) +
            list(cat_path.glob("*.png"))
        )
        n_test = max(1, int(len(images) * TEST_RATIO))
        test_imgs = images[-n_test:]  # 取最后 20% 作为测试集

        correct = 0
        for img_path in tqdm(test_imgs, desc=f"评估 {cat_name:12s}", leave=True):
            try:
                img_tensor = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            except Exception:
                continue

            with torch.no_grad():
                feat = model.encode_image(img_tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            feat_np = feat.cpu().numpy().astype(np.float32)

            distances, indices = index.search(feat_np, TOP_K)
            top_labels = [id2label[int(labels_arr[i])] for i in indices[0]]

            # 加权投票
            vote_scores: dict = {}
            for lbl, score in zip(top_labels, distances[0]):
                vote_scores[lbl] = vote_scores.get(lbl, 0.0) + float(score)
            predicted = max(vote_scores, key=vote_scores.get)

            if predicted == cat_name:
                correct += 1

        acc = correct / len(test_imgs) * 100 if test_imgs else 0
        results[cat_name] = {"total": len(test_imgs), "correct": correct, "accuracy": acc}
        all_correct += correct
        all_total   += len(test_imgs)

    # 汇总输出
    print()
    print("=" * 50)
    print("评估结果汇总")
    print("=" * 50)
    print(f"  {'类别':<15} {'测试数':>6} {'正确':>6} {'准确率':>8}")
    print("-" * 50)
    for cat_name, r in results.items():
        flag = "✓" if r["accuracy"] >= 95 else "△" if r["accuracy"] >= 90 else "✗"
        print(f"  {cat_name:<15} {r['total']:>6} {r['correct']:>6} {r['accuracy']:>7.1f}%  {flag}")
    print("=" * 50)

    overall = all_correct / all_total * 100 if all_total > 0 else 0
    print(f"  {'总体 Top-1 准确率':<15}  {all_total:>6} {all_correct:>6} {overall:>7.1f}%")
    print("=" * 50)

    if overall >= 95:
        print("\n  ✓ 达标！准确率 ≥ 95%")
    elif overall >= 90:
        print("\n  △ 接近目标，建议增加数据量或使用 ViT-L/14 模型")
    else:
        print("\n  ✗ 未达标，建议：1) 增加每类图片数量  2) 检查数据质量")

    return overall


if __name__ == "__main__":
    evaluate()
