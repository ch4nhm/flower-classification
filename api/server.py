# api/server.py
# FastAPI 鲜花识别服务
import json
import numpy as np
import faiss
import torch
import open_clip
from PIL import Image
from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

INDEX_DIR = Path("index")

# ── 启动时加载模型和索引 ────────────────────────────────────
print("正在加载模型和索引...")

with open(INDEX_DIR / "meta.json", encoding="utf-8") as f:
    META = json.load(f)

ID2LABEL   = {int(k): v for k, v in META["id2label"].items()}
LABELS_ARR = np.load(INDEX_DIR / "labels.npy")
FAISS_IDX  = faiss.read_index(str(INDEX_DIR / "flower.index"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, _, PREPROCESS = open_clip.create_model_and_transforms(
    META["model_name"], pretrained=META["pretrained"]
)
MODEL = MODEL.to(DEVICE).eval()
print(f"加载完成，设备: {DEVICE}，支持类别: {list(META['label_map'].keys())}")

# ── FastAPI 应用 ───────────────────────────────────────────
app = FastAPI(
    title="鲜花识别 API",
    description="基于 CLIP + FAISS 的鲜花识别服务",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def recognize_image(img: Image.Image, top_k: int = 7):
    """核心识别逻辑"""
    tensor = PREPROCESS(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = MODEL.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    feat_np = feat.cpu().numpy().astype(np.float32)

    distances, indices = FAISS_IDX.search(feat_np, top_k)
    top_labels = [ID2LABEL[int(LABELS_ARR[i])] for i in indices[0]]
    scores     = distances[0].tolist()

    # 加权投票
    vote_scores: dict = {}
    for label, score in zip(top_labels, scores):
        vote_scores[label] = vote_scores.get(label, 0.0) + score

    total_score = sum(vote_scores.values())
    ranked = sorted(vote_scores.items(), key=lambda x: x[1], reverse=True)

    return {
        "flower":     ranked[0][0],
        "confidence": round(ranked[0][1] / total_score * 100, 2),
        "top_results": [
            {"name": name, "confidence": round(s / total_score * 100, 2)}
            for name, s in ranked
        ]
    }


@app.post("/flower/recognize", summary="识别花卉")
async def recognize(file: UploadFile = File(...), top_k: int = 7):
    """
    上传图片，返回花卉识别结果。
    - **file**: 图片文件（jpg/png/webp）
    - **top_k**: 检索候选数量，默认 7
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件（jpg/png/webp）")

    img_bytes = await file.read()
    try:
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="图片解析失败，请检查文件格式")

    result = recognize_image(img, top_k=top_k)
    return JSONResponse(result)


@app.get("/health", summary="健康检查")
def health():
    return {
        "status":     "ok",
        "device":     DEVICE,
        "model":      META["model_name"],
        "categories": list(META["label_map"].keys()),
        "total_vectors": int(FAISS_IDX.ntotal)
    }


@app.get("/", summary="API 信息")
def root():
    return {
        "name":    "鲜花识别 API",
        "version": "1.0.0",
        "docs":    "/docs",
        "usage":   "POST /flower/recognize  上传图片进行识别"
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
