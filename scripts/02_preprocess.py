#!/usr/bin/env python
# scripts/02_preprocess.py
# 数据预处理：图像清洗 + 数据增强（多来源合并支持）
#
# 用法：
#   python scripts/02_preprocess.py                        # 默认：TF Flowers 增强
#   python scripts/02_preprocess.py --src data/flowers/flower_photos --aug-factor 5
#   python scripts/02_preprocess.py --stats               # 仅统计输出目录

import argparse
import shutil
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from tqdm import tqdm

# ─── 默认路径 ────────────────────────────────────────────────────────────────
DEFAULT_SRC = Path("data/flowers/flower_photos")
DEFAULT_DST = Path("data/flowers_augmented")
AUG_FACTOR  = 5     # 每张原图生成 N 个增强副本
MIN_SIZE    = 64    # 过滤掉小于 64×64 的破损图片

# ─── 变换定义 ────────────────────────────────────────────────────────────────
# 原图标准裁剪（保留一份干净原图入库）
clip_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
])

# 数据增强变换（针对小样本，覆盖多种扰动）
aug_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(degrees=35),
    transforms.ColorJitter(
        brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1
    ),
    transforms.RandomGrayscale(p=0.05),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
])


# ─── 工具函数 ────────────────────────────────────────────────────────────────
def _iter_images(directory: Path) -> list[Path]:
    return (
        list(directory.glob("*.jpg")) +
        list(directory.glob("*.jpeg")) +
        list(directory.glob("*.png"))
    )


def is_valid_image(path: Path) -> bool:
    """快速验证图片是否可读且尺寸达标"""
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path)   # verify 后需重新打开
        w, h = img.size
        return w >= MIN_SIZE and h >= MIN_SIZE
    except Exception:
        return False


def print_stats(dst: Path) -> None:
    """打印增强后数据集统计"""
    if not dst.exists():
        print(f"输出目录不存在：{dst}")
        return
    cats = sorted([d for d in dst.iterdir() if d.is_dir()])
    total = 0
    print(f"\n增强数据集统计（{dst}）：")
    print(f"  {'类别':<20} {'张数':>6}")
    print(f"  {'-'*20} {'-'*6}")
    for cat in cats:
        imgs = _iter_images(cat)
        print(f"  {cat.name:<20} {len(imgs):>6} 张")
        total += len(imgs)
    print(f"  {'─'*28}")
    print(f"  {'合计':<20} {total:>6} 张  ({len(cats)} 类)")


# ─── 核心增强流程 ─────────────────────────────────────────────────────────────
def augment_dataset(
    src_dir: Path = DEFAULT_SRC,
    dst_dir: Path = DEFAULT_DST,
    aug_factor: int = AUG_FACTOR,
    overwrite: bool = False,
) -> None:
    """
    对 src_dir/{class_name}/*.jpg 结构执行增强，输出到 dst_dir/{class_name}/。

    支持多次调用（追加模式）：
      - 已存在的 _orig / _aug 文件不会重复生成（除非 overwrite=True）。
      - 适合先增强 TF Flowers，再以相同 dst_dir 增强 Roboflow 新增类别。
    """
    if not src_dir.exists():
        print(f"错误：源目录不存在 → {src_dir}")
        print("请先运行：python scripts/01_download_data.py")
        return

    categories = sorted([d for d in src_dir.iterdir() if d.is_dir()])
    if not categories:
        print(f"警告：源目录下没有子类别目录 → {src_dir}")
        return

    print(f"源目录  : {src_dir.resolve()}")
    print(f"输出目录: {dst_dir.resolve()}")
    print(f"类别数  : {len(categories)}")
    print(f"增强倍数: {aug_factor}x  （每张原图 → 1 orig + {aug_factor} aug）")
    print()

    total_orig = total_aug = total_skip = 0

    for cat in categories:
        out_cat = dst_dir / cat.name
        out_cat.mkdir(parents=True, exist_ok=True)

        images = sorted(_iter_images(cat))
        valid_images = [p for p in images if is_valid_image(p)]
        invalid = len(images) - len(valid_images)

        print(f"  [{cat.name}] {len(valid_images)} 张有效"
              f"{'（跳过 ' + str(invalid) + ' 张损坏）' if invalid else ''}")

        for img_path in tqdm(valid_images, desc=f"    {cat.name}", leave=False):
            stem = img_path.stem
            orig_dst = out_cat / f"{stem}_orig.jpg"

            try:
                img = Image.open(img_path).convert("RGB")

                # ── 保留标准裁剪原图 ──
                if overwrite or not orig_dst.exists():
                    clip_transform(img).save(orig_dst, quality=95)
                    total_orig += 1
                else:
                    total_skip += 1

                # ── 生成增强副本 ──
                for i in range(aug_factor):
                    aug_dst = out_cat / f"{stem}_aug{i}.jpg"
                    if overwrite or not aug_dst.exists():
                        aug_transform(img).save(aug_dst, quality=90)
                        total_aug += 1
                    else:
                        total_skip += 1

            except (UnidentifiedImageError, OSError) as e:
                print(f"    跳过 {img_path.name}: {e}")

    print()
    print("预处理完成！")
    print(f"  新增原图（裁剪后）: {total_orig:>6} 张")
    print(f"  新增增强副本     : {total_aug:>6} 张")
    print(f"  跳过已存在文件   : {total_skip:>6} 张")
    print(f"  合计新增         : {total_orig + total_aug:>6} 张")


# ─── 入口 ────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="数据增强：将原始图片扩充 N 倍",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python scripts/02_preprocess.py\n"
            "  python scripts/02_preprocess.py --aug-factor 8\n"
            "  python scripts/02_preprocess.py --overwrite\n"
            "  python scripts/02_preprocess.py --stats\n"
        )
    )
    parser.add_argument(
        "--src", type=str, default=str(DEFAULT_SRC),
        metavar="DIR",
        help=f"原始图片目录（默认：{DEFAULT_SRC}）"
    )
    parser.add_argument(
        "--dst", type=str, default=str(DEFAULT_DST),
        metavar="DIR",
        help=f"增强输出目录（默认：{DEFAULT_DST}）"
    )
    parser.add_argument(
        "--aug-factor", type=int, default=AUG_FACTOR,
        metavar="N",
        help=f"每张原图生成 N 个增强副本（默认：{AUG_FACTOR}）"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="强制覆盖已存在的增强文件"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="仅打印增强数据集统计信息"
    )
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if args.stats:
        print_stats(dst)
    else:
        augment_dataset(
            src_dir=src,
            dst_dir=dst,
            aug_factor=args.aug_factor,
            overwrite=args.overwrite,
        )
        print_stats(dst)


if __name__ == "__main__":
    main()
