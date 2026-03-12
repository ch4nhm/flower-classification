#!/usr/bin/env python
# scripts/01_download_data.py
# 下载鲜花数据集：
#   来源1：TensorFlow Flowers（5类，3670张）— Google Storage 直下
#   来源2：Roboflow flowers_classification — API Key 或 SDK 下载
#
# 用法示例：
#   python scripts/01_download_data.py                            # 仅 TF Flowers
#   python scripts/01_download_data.py --roboflow-key YOUR_KEY   # TF + Roboflow(API)
#   python scripts/01_download_data.py --merge-roboflow          # 合并已下载的 Roboflow
#   python scripts/01_download_data.py --stats                   # 仅统计当前数据集

import os
import shutil
import urllib.request
import tarfile
import argparse
from pathlib import Path

# ─── 路径常量 ────────────────────────────────────────────────────────────────
SAVE_DIR   = Path("data/flowers")
TF_OUT_DIR = SAVE_DIR / "flower_photos"
RF_OUT_DIR = Path("data/roboflow")

# Roboflow 公开项目信息
RF_WORKSPACE = "public"
RF_PROJECT   = "flowers_classification"
RF_VERSION   = 1
RF_FORMAT    = "folder"   # 按文件夹分类结构，与 TF Flowers 一致

TF_FLOWERS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org"
    "/example_images/flower_photos.tgz"
)

ROBOFLOW_MANUAL_INFO = """
╔══════════════════════════════════════════════════════════════════╗
║          Roboflow flowers_classification 数据集                  ║
╠══════════════════════════════════════════════════════════════════╣
║  URL: https://public.roboflow.com/classification/               ║
║       flowers_classification                                     ║
║                                                                  ║
║  方式一：API Key 自动下载（推荐）                                 ║
║    python scripts/01_download_data.py --roboflow-key YOUR_KEY   ║
║    获取 Key：https://app.roboflow.com/settings/api              ║
║                                                                  ║
║  方式二：手动下载                                                 ║
║    1. 访问上方 URL 并登录                                        ║
║    2. 点击 "Download Dataset" → 格式选 "Folder Structure"       ║
║    3. 解压到 data/roboflow/                                      ║
║    4. 运行：python scripts/01_download_data.py --merge-roboflow ║
╚══════════════════════════════════════════════════════════════════╝
"""


# ─── 工具函数 ────────────────────────────────────────────────────────────────
def show_progress(block_num: int, block_size: int, total_size: int) -> None:
    """urlretrieve 进度回调"""
    downloaded = block_num * block_size
    pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
    bar = "#" * int(pct // 2)
    mb_done  = downloaded // (1024 * 1024)
    mb_total = total_size // (1024 * 1024)
    print(f"\r  [{bar:<50}] {pct:5.1f}%  ({mb_done}MB / {mb_total}MB)",
          end="", flush=True)


def _iter_images(directory: Path):
    """递归列出目录下所有图片文件"""
    return (
        list(directory.glob("*.jpg")) +
        list(directory.glob("*.jpeg")) +
        list(directory.glob("*.png"))
    )


def _count_dataset(root: Path) -> tuple[int, int]:
    """统计 root/{class_name}/*.jpg 结构的图片数，返回 (类别数, 总张数)"""
    if not root.exists():
        return 0, 0
    cats = [d for d in root.iterdir() if d.is_dir()]
    total = sum(len(_iter_images(c)) for c in cats)
    return len(cats), total


def _count_splits(root: Path) -> tuple[int, int]:
    """统计含 train/valid/test 子目录结构，返回 (去重类别数, 总张数)"""
    cats: set[str] = set()
    total = 0
    for split in ["train", "valid", "test"]:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for cat in split_dir.iterdir():
            if not cat.is_dir():
                continue
            imgs = _iter_images(cat)
            if imgs:
                cats.add(cat.name.lower())
                total += len(imgs)
    # 如果没有 split 子目录，直接读根目录
    if total == 0:
        for cat in root.iterdir():
            if not cat.is_dir():
                continue
            imgs = _iter_images(cat)
            if imgs:
                cats.add(cat.name.lower())
                total += len(imgs)
    return len(cats), total


# ─── TF Flowers 下载 ─────────────────────────────────────────────────────────
def download_tf_flowers() -> Path:
    """下载 TF Flowers（5类：daisy / dandelion / rose / sunflower / tulip）"""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tgz_path = SAVE_DIR / "flower_photos.tgz"

    if TF_OUT_DIR.exists():
        n_cats, n_imgs = _count_dataset(TF_OUT_DIR)
        print(f"[TF Flowers] 已存在 → {n_cats} 类 / {n_imgs} 张，跳过下载")
        return TF_OUT_DIR

    print("[TF Flowers] 开始下载 (~218 MB)...")
    urllib.request.urlretrieve(TF_FLOWERS_URL, tgz_path, reporthook=show_progress)
    print("\n  解压中...")
    with tarfile.open(tgz_path) as f:
        f.extractall(SAVE_DIR)
    tgz_path.unlink(missing_ok=True)

    categories = sorted([d for d in TF_OUT_DIR.iterdir() if d.is_dir()])
    total = 0
    print(f"  解压完成！{len(categories)} 个类别：")
    for cat in categories:
        imgs = _iter_images(cat)
        print(f"    {cat.name:15s}: {len(imgs):4d} 张")
        total += len(imgs)
    print(f"  合计：{total} 张")
    return TF_OUT_DIR


# ─── Roboflow 下载（API Key） ─────────────────────────────────────────────────
def download_roboflow_api(api_key: str) -> Path | None:
    """
    通过官方 roboflow Python SDK 下载 flowers_classification。
    已在 flower_env 中安装：roboflow==1.2.16
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        print("[Roboflow] roboflow 包未安装，运行：pip install roboflow")
        return None

    print(f"[Roboflow] 下载 {RF_WORKSPACE}/{RF_PROJECT} v{RF_VERSION} ...")
    try:
        rf      = Roboflow(api_key=api_key)
        project = rf.workspace(RF_WORKSPACE).project(RF_PROJECT)
        dataset = project.version(RF_VERSION).download(
            RF_FORMAT, location=str(RF_OUT_DIR)
        )
        dest = Path(dataset.location)
        n_cats, n_imgs = _count_splits(dest)
        print(f"  下载完成：{dest}")
        print(f"  共 {n_cats} 类 / {n_imgs} 张")
        return dest
    except Exception as exc:
        print(f"[Roboflow] 下载失败：{exc}")
        print("  请检查 API Key 或网络。")
        print("  获取 API Key：https://app.roboflow.com/settings/api")
        return None


# ─── 合并 Roboflow → TF_OUT_DIR ──────────────────────────────────────────────
def merge_roboflow(roboflow_dir: Path = RF_OUT_DIR) -> None:
    """
    将 Roboflow 数据集合并到 TF Flowers 统一目录结构。

    Roboflow folder 格式：
        data/roboflow/train/{class_name}/*.jpg
        data/roboflow/valid/{class_name}/*.jpg
        data/roboflow/test/{class_name}/*.jpg

    合并后放入：
        data/flowers/flower_photos/{class_name}/rf_{split}_{filename}

    类名映射（Roboflow → TF 标准名）：
        Daisy        → daisy
        Dandelion    → dandelion
        Rose         → rose
        Sunflower    → sunflower
        Tulip        → tulip
        其他新类名   → 直接小写+下划线作为新类别目录
    """
    rf_path = Path(roboflow_dir)
    if not rf_path.exists():
        print(f"[Merge] 错误：Roboflow 目录不存在 → {rf_path}")
        print("  请先下载：python scripts/01_download_data.py --roboflow-key YOUR_KEY")
        return

    if not TF_OUT_DIR.exists():
        print("[Merge] TF Flowers 目录不存在，先下载...")
        download_tf_flowers()

    # 确定 split 目录列表（支持有/无 split 两种结构）
    splits = ["train", "valid", "test"]
    split_dirs = [rf_path / s for s in splits if (rf_path / s).exists()]
    if not split_dirs:
        # 没有 split 子目录，rf_path 直接含类别目录
        split_dirs = [rf_path]
        splits     = [""]

    merged_count  = 0
    skipped_count = 0
    class_stats: dict[str, int] = {}

    for split_dir, split_name in zip(split_dirs, splits):
        for cat_dir in sorted(split_dir.iterdir()):
            if not cat_dir.is_dir():
                continue
            # 标准化类名
            cat_norm = cat_dir.name.lower().replace(" ", "_")
            dst_cat  = TF_OUT_DIR / cat_norm
            dst_cat.mkdir(parents=True, exist_ok=True)

            images = _iter_images(cat_dir)
            prefix = f"rf_{split_name}_" if split_name else "rf_"

            for img_path in images:
                dst_name = prefix + img_path.name
                dst_file = dst_cat / dst_name
                if dst_file.exists():
                    skipped_count += 1
                    continue
                shutil.copy2(img_path, dst_file)
                merged_count += 1
                class_stats[cat_norm] = class_stats.get(cat_norm, 0) + 1

    print(f"[Merge] 合并完成：新增 {merged_count} 张，跳过重复 {skipped_count} 张")
    if class_stats:
        print("  新增明细：")
        for cls, cnt in sorted(class_stats.items()):
            print(f"    {cls:20s}: +{cnt} 张")

    print_dataset_stats()


# ─── 统计 ────────────────────────────────────────────────────────────────────
def print_dataset_stats() -> None:
    """打印当前合并后数据集的统计信息"""
    if not TF_OUT_DIR.exists():
        print("[Stats] 数据集目录不存在，请先下载")
        return
    categories = sorted([d for d in TF_OUT_DIR.iterdir() if d.is_dir()])
    total = 0
    print(f"\n当前数据集统计（{TF_OUT_DIR}）：")
    print(f"  {'类别':<20} {'张数':>6}")
    print(f"  {'-'*20} {'-'*6}")
    for cat in categories:
        imgs = _iter_images(cat)
        print(f"  {cat.name:<20} {len(imgs):>6} 张")
        total += len(imgs)
    print(f"  {'─'*28}")
    print(f"  {'合计':<20} {total:>6} 张  ({len(categories)} 类)")


# ─── 入口 ────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="下载并管理鲜花数据集（TF Flowers + Roboflow）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python scripts/01_download_data.py                          # 仅 TF Flowers\n"
            "  python scripts/01_download_data.py --roboflow-key API_KEY  # TF + Roboflow\n"
            "  python scripts/01_download_data.py --merge-roboflow        # 合并已有 Roboflow\n"
            "  python scripts/01_download_data.py --stats                 # 查看数据统计\n"
        )
    )
    parser.add_argument(
        "--roboflow-key", type=str, default=None,
        metavar="API_KEY",
        help="Roboflow API Key，用于自动下载 flowers_classification"
    )
    parser.add_argument(
        "--merge-roboflow", action="store_true",
        help="将 data/roboflow/ 中已下载的数据合并到 TF Flowers 目录"
    )
    parser.add_argument(
        "--roboflow-dir", type=str, default=str(RF_OUT_DIR),
        metavar="DIR",
        help=f"Roboflow 数据目录（默认：{RF_OUT_DIR}）"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="仅打印当前数据集统计信息"
    )
    args = parser.parse_args()

    if args.stats:
        print_dataset_stats()

    elif args.roboflow_key:
        # 1. 下载 TF Flowers
        download_tf_flowers()
        # 2. 通过 API 下载 Roboflow
        rf_dir = download_roboflow_api(args.roboflow_key)
        # 3. 合并
        if rf_dir:
            merge_roboflow(rf_dir)
        else:
            print(ROBOFLOW_MANUAL_INFO)

    elif args.merge_roboflow:
        # 仅合并已下载的数据
        if not TF_OUT_DIR.exists():
            download_tf_flowers()
        merge_roboflow(Path(args.roboflow_dir))

    else:
        # 默认：只下载 TF Flowers，并提示 Roboflow
        download_tf_flowers()
        print(ROBOFLOW_MANUAL_INFO)
        print_dataset_stats()


if __name__ == "__main__":
    main()
