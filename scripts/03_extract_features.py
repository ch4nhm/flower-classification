# scripts/03_extract_features.py
# 使用 CLIP ViT-L/14 提取图片特征向量
import os
import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import open_clip
from tqdm import tqdm

DATA_DIR   = Path("data/flowers_augmented")
OUTPUT_DIR = Path("index")
MODEL_NAME = "ViT-L-14"
PRETRAINED = "openai"
BATCH_SIZE = 32


def extract_features():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 检查数据目录
    if not DATA_DIR.exists():
        print(f"错误：增强数据目录不存在 {DATA_DIR}")
        print("请先运行 python scripts/02_preprocess.py")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print(f"加载 CLIP 模型: {MODEL_NAME} ({PRETRAINED})...")
    print(f"  首次运行会自动下载模型（约 890MB），请耐心等待...")

    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    model = model.to(device).eval()
    print(f"  模型加载完成！向量维度: {model.visual.output_dim}")
    print()

    all_features = []
    all_labels   = []
    all_paths    = []

    categories = sorted([d for d in DATA_DIR.iterdir() if d.is_dir()])
    label_map  = {cat.name: idx for idx, cat in enumerate(categories)}
    print(f"类别映射: {label_map}")
    print()

    for cat in tqdm(categories, desc="提取特征"):
        images = sorted(
            list(cat.glob("*.jpg")) +
            list(cat.glob("*.jpeg")) +
            list(cat.glob("*.png"))
        )
        label_idx = label_map[cat.name]

        for i in range(0, len(images), BATCH_SIZE):
            batch_paths = images[i:i + BATCH_SIZE]
            batch_imgs, valid_paths = [], []

            for p in batch_paths:
                try:
                    img = preprocess(Image.open(p).convert("RGB"))
                    batch_imgs.append(img)
                    valid_paths.append(str(p))
                except Exception as e:
                    print(f"  跳过 {p.name}: {e}")

            if not batch_imgs:
                continue

            batch_tensor = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                if device == "cuda":
                    with torch.cuda.amp.autocast():
                        feats = model.encode_image(batch_tensor)
                else:
                    feats = model.encode_image(batch_tensor)
                # L2 归一化（余弦相似度）
                feats = feats / feats.norm(dim=-1, keepdim=True)

            all_features.append(feats.cpu().numpy().astype(np.float32))
            all_labels.extend([label_idx] * len(valid_paths))
            all_paths.extend(valid_paths)

    features_arr = np.vstack(all_features)  # shape: (N, 768)
    labels_arr   = np.array(all_labels, dtype=np.int32)

    # 保存
    np.save(OUTPUT_DIR / "features.npy", features_arr)
    np.save(OUTPUT_DIR / "labels.npy",   labels_arr)

    meta = {
        "label_map":    label_map,
        "id2label":     {str(v): k for k, v in label_map.items()},
        "image_paths":  all_paths,
        "model_name":   MODEL_NAME,
        "pretrained":   PRETRAINED,
        "vector_dim":   int(features_arr.shape[1]),
        "total_images": int(len(all_paths))
    }
    with open(OUTPUT_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print()
    print(f"特征提取完成！")
    print(f"  向量数量: {features_arr.shape[0]}")
    print(f"  向量维度: {features_arr.shape[1]}")
    print(f"  保存路径: {OUTPUT_DIR.resolve()}")
    for cat_name, idx in label_map.items():
        count = int((labels_arr == idx).sum())
        print(f"    {cat_name:15s}: {count} 张")


if __name__ == "__main__":
    extract_features()
