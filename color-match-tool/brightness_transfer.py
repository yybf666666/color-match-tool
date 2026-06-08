#!/usr/bin/env python3
"""分区域 Lab 调色：识别区域、计算差异、分区域应用到 RAW 并输出 16-bit 线性 TIFF。"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import piexif
import rawpy
import tifffile
import tifftools
from PIL import Image

RAW_EXTENSIONS = {".cr2", ".cr3", ".arw", ".nef"}
LINEAR_IMAGE_SUFFIXES = {".tif", ".tiff"}
OUTPUT_LINEAR_SUFFIXES = {".tif", ".tiff"}

# 复制元数据时跳过与图像数据/几何相关的 TIFF 标签
_METADATA_SKIP_TAGS = frozenset(
    {
        256,  # ImageWidth
        257,  # ImageLength
        258,  # BitsPerSample
        259,  # Compression
        262,  # PhotometricInterpretation
        266,  # FillOrder
        273,  # StripOffsets
        277,  # SamplesPerPixel
        278,  # RowsPerStrip
        279,  # StripByteCounts
        284,  # PlanarConfiguration
        296,  # ResolutionUnit
        317,  # Predictor
        322,  # TileWidth
        323,  # TileLength
        324,  # TileOffsets
        325,  # TileByteCounts
        330,  # SubIFDs（RAW 内嵌预览，不应写入输出）
        338,  # ExtraSamples
        339,  # SampleFormat
        530,  # YCbCrSubSampling
        531,  # YCbCrPositioning
        532,  # ReferenceBlackWhite
    }
)

_ORIENTATION_TAG = 274
_EXIF_IFD_TAG = 34665
_PIXEL_X_TAG = 40962
_PIXEL_Y_TAG = 40963


def is_raw_path(path: Path) -> bool:
    return path.suffix.lower() in RAW_EXTENSIONS


def is_linear_image_path(path: Path) -> bool:
    return path.suffix.lower() in LINEAR_IMAGE_SUFFIXES


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    mask = srgb > 0.04045
    linear = np.empty_like(srgb)
    linear[mask] = ((srgb[mask] + 0.055) / 1.055) ** 2.4
    linear[~mask] = srgb[~mask] / 12.92
    return linear


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, None)
    mask = linear > 0.0031308
    srgb = np.empty_like(linear)
    srgb[mask] = 1.055 * (linear[mask] ** (1.0 / 2.4)) - 0.055
    srgb[~mask] = 12.92 * linear[~mask]
    return np.clip(srgb, 0.0, 1.0)


def uint16_to_linear(rgb16: np.ndarray) -> np.ndarray:
    return rgb16.astype(np.float32) / 65535.0


def linear_to_uint16(rgb_linear: np.ndarray) -> np.ndarray:
    return (np.clip(rgb_linear, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)


def raw_to_linear_uint16(path: Path) -> np.ndarray:
    """使用 rawpy 将 RAW 解码为 16-bit 线性 RGB。"""
    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            bright=1.0,
            output_bps=16,
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.sRGB,
        )
    if rgb16.dtype != np.uint16:
        rgb16 = np.clip(rgb16, 0, 65535).astype(np.uint16)
    return rgb16


def _piexif_value_to_tifftools_tag(tag: int, value: object) -> dict:
    """将 piexif 标签值转换为 tifftools 可写入的 tag 结构。"""
    if isinstance(value, bytes):
        return {"datatype": tifftools.Datatype.UNDEFINED, "data": value}
    if isinstance(value, int):
        datatype = tifftools.Datatype.LONG if value > 0xFFFF else tifftools.Datatype.SHORT
        return {"datatype": datatype, "data": value}
    if isinstance(value, tuple) and value and all(isinstance(item, tuple) for item in value):
        data = [part for pair in value for part in pair]
        return {"datatype": tifftools.Datatype.RATIONAL, "data": data}
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(x, int) for x in value):
        return {"datatype": tifftools.Datatype.RATIONAL, "data": list(value)}
    if isinstance(value, str):
        return {"datatype": tifftools.Datatype.ASCII, "data": value}
    raise TypeError(f"不支持的 EXIF 标签类型: tag={tag}, type={type(value).__name__}")


def _metadata_tags_from_piexif(exif_dict: dict) -> dict[int, dict]:
    """从 piexif 字典构建可写入 TIFF 的元数据标签。"""
    tags: dict[int, dict] = {}
    for tag, value in exif_dict.get("0th", {}).items():
        tags[tag] = _piexif_value_to_tifftools_tag(tag, value)

    for section, pointer_tag in (
        ("Exif", tifftools.Tag.EXIFIFD.value),
        ("GPS", tifftools.Tag.GPSIFD.value),
        ("Interop", tifftools.Tag.InteroperabilityIFD.value),
    ):
        section_tags = exif_dict.get(section)
        if not section_tags:
            continue
        ifd = {"tags": {}}
        for tag, value in section_tags.items():
            ifd["tags"][tag] = _piexif_value_to_tifftools_tag(tag, value)
        tags[pointer_tag] = {"datatype": tifftools.Datatype.IFD, "ifds": [[ifd]]}
    return tags


def _read_metadata_tags(source: Path) -> dict[int, dict] | None:
    """从源文件读取可复制的 TIFF/RAW 元数据标签。"""
    try:
        src_info = tifftools.read_tiff(str(source))
    except tifftools.exceptions.TifftoolsError:
        try:
            exif_dict = piexif.load(str(source))
        except (piexif.InvalidImageDataError, ValueError, OSError):
            return None
        tags = _metadata_tags_from_piexif(exif_dict)
        return tags or None

    src_ifd = src_info["ifds"][0]["tags"]
    tags = {
        tag: copy.deepcopy(value)
        for tag, value in src_ifd.items()
        if tag not in _METADATA_SKIP_TAGS
    }
    return tags or None


def _tag_scalar(tag: dict | None) -> int | None:
    if not tag:
        return None
    data = tag.get("data")
    if isinstance(data, list):
        return data[0] if data else None
    if isinstance(data, int):
        return data
    return None


def _normalize_metadata_for_output(tags: dict[int, dict], width: int, height: int) -> None:
    """
    校正与像素布局冲突的元数据。

    rawpy 解码 RAW 时已经按正确方向写出像素，但原图 EXIF 常带 Orientation=6/8，
    若原样复制会导致看图软件再次旋转。
    """
    tags[_ORIENTATION_TAG] = {
        "datatype": tifftools.Datatype.SHORT,
        "data": [1],
    }

    exif_tag = tags.get(_EXIF_IFD_TAG)
    if not exif_tag or not exif_tag.get("ifds"):
        return

    exif_ifd = exif_tag["ifds"][0][0]["tags"]
    exif_ifd[_PIXEL_X_TAG] = {
        "datatype": tifftools.Datatype.LONG,
        "data": [width],
    }
    exif_ifd[_PIXEL_Y_TAG] = {
        "datatype": tifftools.Datatype.LONG,
        "data": [height],
    }


def _linear_cache_dir(raw_path: Path, linear_tiff_dir: Path | None) -> Path:
    if linear_tiff_dir is not None:
        return linear_tiff_dir
    return raw_path.parent / ".cache"


def _linear_cache_path(raw_path: Path, linear_tiff_dir: Path | None) -> Path:
    cache_dir = _linear_cache_dir(raw_path, linear_tiff_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{raw_path.stem}.linear.tif"


def copy_metadata_to_tiff(source: Path, dest: Path) -> bool:
    """将源文件中的 EXIF/XMP 等元数据写入目标 TIFF，保留图像数据不变。"""
    if not source.is_file() or not dest.is_file():
        return False

    metadata_tags = _read_metadata_tags(source)
    if not metadata_tags:
        return False

    try:
        dst_info = tifftools.read_tiff(str(dest))
    except (tifftools.exceptions.TifftoolsError, OSError):
        return False

    dst_ifd = dst_info["ifds"][0]["tags"]
    width = _tag_scalar(dst_ifd.get(256))
    height = _tag_scalar(dst_ifd.get(257))
    if width is None or height is None:
        return False

    for tag, value in metadata_tags.items():
        if tag not in _METADATA_SKIP_TAGS:
            dst_ifd[tag] = copy.deepcopy(value)

    _normalize_metadata_for_output(dst_ifd, width, height)

    tmp_path = dest.with_name(f"{dest.stem}.meta.tmp{dest.suffix}")
    try:
        if tmp_path.exists():
            tmp_path.unlink()
        tifftools.write_tiff(dst_info, str(tmp_path))
        tmp_path.replace(dest)
    except (tifftools.exceptions.TifftoolsError, OSError):
        if tmp_path.exists():
            tmp_path.unlink()
        return False
    return True


def save_linear_tiff(
    rgb16: np.ndarray, path: Path, metadata_source: Path | None = None
) -> bool:
    """保存 16-bit 线性 RGB TIFF。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, rgb16, photometric="rgb", compression="deflate")
    if metadata_source is None:
        return False
    return copy_metadata_to_tiff(metadata_source, path)


_SRGB_ICC_CACHE: bytes | None = None


def _srgb_icc_profile() -> bytes | None:
    """获取 sRGB ICC 配置文件字节（用于嵌入 TIFF）。"""
    global _SRGB_ICC_CACHE
    if _SRGB_ICC_CACHE is None:
        try:
            from PIL import ImageCms

            profile = ImageCms.createProfile("sRGB")
            _SRGB_ICC_CACHE = ImageCms.ImageCmsProfile(profile).tobytes()
        except Exception:
            _SRGB_ICC_CACHE = b""
    return _SRGB_ICC_CACHE or None


def save_srgb_tiff(
    rgb_linear: np.ndarray, path: Path, metadata_source: Path | None = None
) -> bool:
    """
    保存 16-bit sRGB（gamma 编码）TIFF。

    与预览/参考图外观一致：PS、看图软件打开即正常显示，
    同时保留 16-bit 精度，嵌入 sRGB ICC 配置。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    srgb = linear_to_srgb(rgb_linear)
    rgb16 = (np.clip(srgb, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    tifffile.imwrite(
        path,
        rgb16,
        photometric="rgb",
        compression="deflate",
        iccprofile=_srgb_icc_profile(),
    )
    if metadata_source is None:
        return False
    return copy_metadata_to_tiff(metadata_source, path)


def save_preview_jpg(rgb_linear: np.ndarray, path: Path) -> None:
    """保存 sRGB 预览 JPG，便于普通看图软件查看。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    srgb = linear_to_srgb(rgb_linear)
    out = (srgb * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(path, quality=95)


def load_linear_image(path: Path) -> np.ndarray:
    """加载 16-bit 线性 RGB TIFF，返回 float32 线性 RGB [0, 1]。"""
    rgb = tifffile.imread(path)
    if rgb.dtype != np.uint16:
        raise ValueError(f"文件不是 16-bit 格式: {path}")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"文件不是 RGB 格式: {path}")
    return uint16_to_linear(rgb)


def raw_to_linear_tiff(raw_path: Path, tiff_path: Path | None = None) -> tuple[Path, np.ndarray]:
    """RAW -> 16-bit linear TIFF，并返回路径与 float32 线性 RGB。"""
    if tiff_path is None:
        tiff_path = raw_path.with_name(f"{raw_path.stem}.linear.tif")

    if tiff_path.is_file() and tiff_path.stat().st_mtime >= raw_path.stat().st_mtime:
        return tiff_path, load_linear_image(tiff_path)

    rgb16 = raw_to_linear_uint16(raw_path)
    save_linear_tiff(rgb16, tiff_path)
    return tiff_path, uint16_to_linear(rgb16)


def load_image(path: Path, linear_tiff_dir: Path | None = None) -> tuple[np.ndarray, str]:
    """加载图片为 float32 线性 RGB [0, 1]。"""
    suffix = path.suffix.lower()

    if is_raw_path(path):
        tiff_path = _linear_cache_path(path, linear_tiff_dir)
        tiff_path, rgb_linear = raw_to_linear_tiff(path, tiff_path)
        return rgb_linear, f"RAW -> 16-bit linear TIFF ({tiff_path.name})"

    if is_linear_image_path(path):
        return load_linear_image(path), "16-bit linear TIFF"

    with Image.open(path) as img:
        srgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return srgb_to_linear(srgb), f"8-bit {suffix} (sRGB -> linear)"


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """线性 RGB [0,1] -> CIE Lab。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    x /= 0.95047
    z /= 1.08883

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    l = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([l, a, b_ch], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIE Lab -> 线性 RGB [0,1]。"""
    l, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (l + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b_ch / 200.0

    def finv(t: np.ndarray) -> np.ndarray:
        t3 = t**3
        return np.where(t3 > 0.008856, t3, (t - 16.0 / 116.0) / 7.787)

    x = 0.95047 * finv(fx)
    y = finv(fy)
    z = 1.08883 * finv(fz)

    r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314
    g = x * -0.9692660 + y * 1.8760108 + z * 0.0415560
    b = x * 0.0556434 + y * -0.2040259 + z * 1.0572252

    return np.clip(np.stack([r, g, b], axis=-1), 0.0, None)


def resize_array(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """双线性缩放数组到目标高宽。"""
    th, tw = target_hw
    if arr.shape[0] == th and arr.shape[1] == tw:
        return arr

    if arr.ndim == 2:
        img = Image.fromarray(arr.astype(np.float32))
        return np.asarray(img.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)

    channels = []
    for i in range(arr.shape[2]):
        ch = Image.fromarray(arr[..., i].astype(np.float32))
        channels.append(
            np.asarray(ch.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
        )
    return np.stack(channels, axis=-1)


def compute_local_lab_difference(
    original_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    field_max_edge: int = 1024,
) -> np.ndarray:
    """
    逐像素（local）理解参考图相对原图的 Lab 改变。

    在降采样分辨率上计算 (参考图 - 原图) 的 Lab 差异场：
    - 既能捕捉天空/主体/背景等局部的色调与颜色变化，
    - 又能平滑过渡，避免放大噪点和轻微对齐误差，
    - 应用回原图时保留原图的高频细节。

    返回与原图同尺寸的 HxWx3 差异场（ΔL, Δa, Δb）。
    """
    orig_lab = rgb_to_lab(original_rgb)
    ref_lab = rgb_to_lab(reference_rgb)
    if ref_lab.shape[:2] != orig_lab.shape[:2]:
        ref_lab = resize_array(ref_lab, orig_lab.shape[:2])

    h, w = orig_lab.shape[:2]
    scale = field_max_edge / max(h, w)
    if scale < 1.0:
        small_hw = (max(int(round(h * scale)), 1), max(int(round(w * scale)), 1))
        orig_small = resize_array(orig_lab, small_hw)
        ref_small = resize_array(ref_lab, small_hw)
        delta = resize_array(ref_small - orig_small, (h, w))
    else:
        delta = ref_lab - orig_lab
    return delta.astype(np.float32)


def apply_lab_difference(
    target_rgb_linear: np.ndarray,
    delta_lab: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """
    将 Lab 差异场应用到目标线性图像。

    result_lab = target_lab + strength * Δlab
    当 target 即为原图、strength=1 时，低频部分还原为参考图的色调，
    高频细节仍来自原图。
    """
    target_lab = rgb_to_lab(target_rgb_linear)
    field = delta_lab
    if field.shape[:2] != target_lab.shape[:2]:
        field = resize_array(field, target_lab.shape[:2])
    result_lab = target_lab + field * strength
    result_lab[..., 0] = np.clip(result_lab[..., 0], 0.0, 100.0)
    return lab_to_rgb(result_lab)


def grading_field_summary(field: np.ndarray) -> dict[str, np.ndarray]:
    """统计调色场的平均亮度差与颜色差。"""
    return {
        "mean": np.mean(field, axis=(0, 1)),
        "std": np.std(field, axis=(0, 1)),
    }


def save_image(
    rgb_linear: np.ndarray,
    path: Path,
    linear: bool = False,
    metadata_source: Path | None = None,
    write_preview: bool = True,
) -> tuple[Path | None, bool]:
    """
    保存图片。

    - .tif/.tiff：默认 16-bit sRGB（外观与参考图一致）；linear=True 时输出 16-bit 线性
    - 其余格式：8-bit sRGB

    输出 TIFF 时自动附带 _preview.jpg 预览图；
    metadata_source 指定时，将其 EXIF/XMP 写入输出 TIFF。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in OUTPUT_LINEAR_SUFFIXES:
        if linear:
            metadata_copied = save_linear_tiff(
                linear_to_uint16(rgb_linear), path, metadata_source
            )
        else:
            metadata_copied = save_srgb_tiff(rgb_linear, path, metadata_source)
        preview_path = None
        if write_preview:
            preview_path = path.with_name(f"{path.stem}_preview.jpg")
            save_preview_jpg(rgb_linear, preview_path)
        return preview_path, metadata_copied
    save_preview_jpg(rgb_linear, path)
    return None, False


def save_grading_field_preview(field: np.ndarray, path: Path) -> None:
    """将调色场编码为可视化 16-bit TIFF。"""
    preview = np.empty(field.shape, dtype=np.float32)
    preview[..., 0] = np.clip(field[..., 0], 0.0, 100.0) / 100.0
    preview[..., 1] = np.clip((field[..., 1] + 128.0) / 256.0, 0.0, 1.0)
    preview[..., 2] = np.clip((field[..., 2] + 128.0) / 256.0, 0.0, 1.0)
    save_linear_tiff(linear_to_uint16(preview), path)


def format_lab_delta(delta: np.ndarray) -> str:
    return f"ΔL={delta[0]:+.2f}, Δa={delta[1]:+.2f}, Δb={delta[2]:+.2f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="逐像素 Lab 差异迁移：理解参考图对原图的局部改变，作用回原图。"
    )
    parser.add_argument(
        "-o", "--original", required=True, type=Path, help="原图路径（与参考图为同一画面）"
    )
    parser.add_argument(
        "-r", "--reference", required=True, type=Path, help="AI 参考图路径（原图的成片）"
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="待校正的 RAW/线性图像（默认使用原图）",
    )
    parser.add_argument(
        "-out",
        "--output",
        required=True,
        type=Path,
        help="输出路径（推荐 .tif 16-bit 线性 TIFF）",
    )
    parser.add_argument(
        "-s",
        "--strength",
        type=float,
        default=1.0,
        help="调色强度，0~1，1=最接近参考图（默认 1.0）",
    )
    parser.add_argument(
        "--field-scale",
        type=int,
        default=1024,
        help="差异场计算的最大边长，越大越贴近参考图局部、越小过渡越柔和（默认 1024）",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="输出 16-bit 线性 TIFF（默认输出 16-bit sRGB，外观与参考图一致）",
    )
    parser.add_argument(
        "--linear-tiff-dir",
        type=Path,
        default=None,
        help="RAW 转换后的 16-bit linear TIFF 缓存目录（默认 ./.cache）",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="不生成 _preview.jpg 预览图",
    )
    parser.add_argument(
        "--save-field",
        type=Path,
        default=None,
        help="可选，保存 Lab 差异场预览 TIFF",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not 0.0 <= args.strength <= 1.0:
        print("错误：strength 必须在 0~1 之间", file=sys.stderr)
        return 1
    if args.field_scale < 16:
        print("错误：field-scale 必须 >= 16", file=sys.stderr)
        return 1

    for name, path in [
        ("原图", args.original),
        ("参考图", args.reference),
    ]:
        if not path.is_file():
            print(f"错误：{name}不存在: {path}", file=sys.stderr)
            return 1

    input_path = args.input or args.original
    if not input_path.is_file():
        print(f"错误：输入图不存在: {input_path}", file=sys.stderr)
        return 1

    linear_tiff_dir = args.linear_tiff_dir
    if linear_tiff_dir is not None:
        linear_tiff_dir.mkdir(parents=True, exist_ok=True)

    try:
        original, orig_src = load_image(args.original, linear_tiff_dir)
        reference, ref_src = load_image(args.reference, linear_tiff_dir)
        target, input_src = load_image(input_path, linear_tiff_dir)
    except (OSError, ValueError, rawpy.LibRawFileUnsupportedError) as exc:
        print(f"错误：无法读取图片: {exc}", file=sys.stderr)
        return 1

    delta_lab = compute_local_lab_difference(
        original,
        reference,
        field_max_edge=args.field_scale,
    )
    summary = grading_field_summary(delta_lab)

    result = apply_lab_difference(target, delta_lab, strength=args.strength)

    try:
        preview_path, metadata_copied = save_image(
            result,
            args.output,
            linear=args.linear,
            metadata_source=args.original,
            write_preview=not args.no_preview,
        )
        if args.save_field is not None:
            save_grading_field_preview(delta_lab, args.save_field)
    except OSError as exc:
        print(f"错误：无法保存图片: {exc}", file=sys.stderr)
        return 1

    print(f"原图: {orig_src}")
    print(f"参考图: {ref_src}")
    print(f"输入图: {input_src}")
    print(f"差异场尺寸: {delta_lab.shape[1]}x{delta_lab.shape[0]}（计算边长 {args.field_scale}）")
    print("Lab 差异均值:", format_lab_delta(summary["mean"]))
    print("Lab 差异标准差:", format_lab_delta(summary["std"]))
    print(f"调色强度: {args.strength:.2f}")
    print(f"已保存: {args.output}")
    if preview_path is not None:
        print(f"预览图: {preview_path}")
        if metadata_copied:
            print(f"EXIF/XMP 已从原图写入: {args.original.name}")
        if args.linear:
            print("TIFF 为 16-bit 线性数据，在普通看图软件会偏暗，请在 PS/LR 线性流程中查看")
        else:
            print("TIFF 为 16-bit sRGB（含 ICC），外观与参考图一致，PS 直接打开即可")
    if args.save_field is not None:
        print(f"差异场预览: {args.save_field}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
