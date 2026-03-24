import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def list_mp4_files(input_dir: Path, recursive: bool) -> List[Path]:
    input_dir = input_dir.expanduser().resolve()
    if recursive:
        patterns = ["**/*.mp4", "**/*.MP4"]
    else:
        patterns = ["*.mp4", "*.MP4"]

    files: List[Path] = []
    for pat in patterns:
        files.extend(input_dir.glob(pat))
    # 去重（不同大小写模式可能重合）
    return sorted({p.resolve() for p in files})


def clip_region(
    x1: int,
    x2: int,
    y1: int,
    y2: int,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))
    return x1, x2, y1, y2


def process_video(
    in_path: Path,
    out_path: Path,
    x1: int,
    x2: int,
    y1: int,
    y2: int,
    frame_start: Optional[int],
    frame_end: Optional[int],
    codec: str,
) -> None:
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        # 某些视频元数据不完整时会出现 0；这里直接使用读取到的第一帧会更稳，但实现会变复杂
        raise RuntimeError(f"视频分辨率读取失败: {in_path} ({width}x{height})")

    if frame_start is not None and frame_end is not None and frame_start > frame_end:
        raise ValueError("frame_start 不能大于 frame_end")

    # OpenCV 写视频：fourcc 由 codec 决定
    # 注意：不同 codec 的压缩可能导致像素级别“不完全一致”。脚本会保证“遮罩区域外像素不被改动”，但编码可能仍引入微小差异。
    fourcc = cv2.VideoWriter_fourcc(*codec)
    # fps 可能为 0（坏元数据）。尽量兜底：若 fps<=0，退回 30
    if fps is None or fps <= 0:
        fps = 30.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建输出视频: {out_path}")

    x1c, x2c, y1c, y2c = clip_region(x1, x2, y1, y2, width, height)
    if x1c >= x2c or y1c >= y2c:
        raise ValueError(f"遮罩区域越界或为空: x({x1},{x2}) y({y1},{y2}) -> 实际({x1c},{x2c})({y1c},{y2c})")

    frame_idx = 0
    mask_color = (0, 0, 0)  # BGR 黑色

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        do_mask = True
        if frame_start is not None:
            do_mask = frame_idx >= frame_start
        if frame_end is not None:
            do_mask = do_mask and (frame_idx <= frame_end)

        if do_mask:
            # 仅修改指定矩形区域；其他区域保持原像素不变
            frame[y1c:y2c, x1c:x2c] = mask_color

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def process_video_ffv1_lossless(
    in_path: Path,
    out_path: Path,
    x1: int,
    x2: int,
    y1: int,
    y2: int,
    frame_start: Optional[int],
    frame_end: Optional[int],
) -> None:
    """
    严格逐像素一致版本：使用 ffmpeg + ffv1 无损编码。
    我们将 OpenCV 解码得到的原始帧（BGR）在遮罩区域置黑后，
    以 rawvideo(rgb24) 流式写入 ffmpeg，再由 ffv1 写出。
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "未找到 ffmpeg 可执行文件，无法使用无损模式。请先安装 ffmpeg 并确保可在 PATH 中运行。"
        )

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        raise RuntimeError(f"视频分辨率读取失败: {in_path} ({width}x{height})")

    if frame_start is not None and frame_end is not None and frame_start > frame_end:
        raise ValueError("frame_start 不能大于 frame_end")

    x1c, x2c, y1c, y2c = clip_region(x1, x2, y1, y2, width, height)
    if x1c >= x2c or y1c >= y2c:
        raise ValueError(f"遮罩区域越界或为空: x({x1},{x2}) y({y1},{y2}) -> 实际({x1c},{x2c})({y1c},{y2c})")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fps is None or fps <= 0:
        fps = 30.0

    # rawvideo 输入：rgb24；我们把 OpenCV 的 BGR 帧按通道反转成 RGB，再写入。
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(float(fps)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "ffv1",
        "-pix_fmt",
        "rgb24",
        "-vsync",
        "0",
        "-loglevel",
        "error",
        str(out_path),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    if proc.stdin is None:
        cap.release()
        raise RuntimeError("ffmpeg 启动失败：无法获取 stdin 管道")

    try:
        frame_idx = 0
        mask_color_bgr = (0, 0, 0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            do_mask = True
            if frame_start is not None:
                do_mask = frame_idx >= frame_start
            if frame_end is not None:
                do_mask = do_mask and (frame_idx <= frame_end)

            if do_mask:
                frame[y1c:y2c, x1c:x2c] = mask_color_bgr

            # BGR -> RGB（纯通道重排，不做颜色转换）
            frame_rgb = frame[:, :, ::-1]
            proc.stdin.write(frame_rgb.tobytes())
            frame_idx += 1
    except Exception:
        # 出错时终止 ffmpeg，避免残留进程占用资源
        proc.kill()
        raise
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        cap.release()

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg 编码失败，退出码: {ret}")


def verify_video(
    in_path: Path,
    out_path: Path,
    x1: int,
    x2: int,
    y1: int,
    y2: int,
    verify_tolerance: int,
) -> None:
    """
    像素级校验：只比较遮罩矩形外的像素，遮罩区域内不参与一致性要求。
    一旦发现不一致，打印差异并抛出异常（由 main 捕获终止）。
    """
    if verify_tolerance < 0:
        raise ValueError("--verify-tolerance 不能为负数")

    cap1 = cv2.VideoCapture(str(in_path))
    if not cap1.isOpened():
        raise RuntimeError(f"无法打开原视频用于校验: {in_path}")
    cap2 = cv2.VideoCapture(str(out_path))
    if not cap2.isOpened():
        raise RuntimeError(f"无法打开输出视频用于校验: {out_path}")

    try:
        width1 = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height1 = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
        height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width1 <= 0 or height1 <= 0 or width2 <= 0 or height2 <= 0:
            raise RuntimeError(f"校验阶段分辨率读取失败: {in_path.name}")
        if (width1, height1) != (width2, height2):
            raise RuntimeError(
                f"校验失败：分辨率不一致: {in_path.name} "
                f"orig={width1}x{height1} out={width2}x{height2}"
            )

        x1c, x2c, y1c, y2c = clip_region(x1, x2, y1, y2, width1, height1)
        outside_mask2d = np.ones((height1, width1), dtype=bool)
        outside_mask2d[y1c:y2c, x1c:x2c] = False

        frame_idx = 0
        while True:
            ret1, f1 = cap1.read()
            ret2, f2 = cap2.read()

            if not ret1 and not ret2:
                break  # 两边都结束
            if ret1 != ret2:
                raise RuntimeError(
                    f"校验失败：帧数不一致: {in_path.name} at frame {frame_idx} "
                    f"orig_ret={ret1} out_ret={ret2}"
                )

            if f1 is None or f2 is None:
                raise RuntimeError(f"校验失败：读取到空帧: {in_path.name} at {frame_idx}")

            if f1.shape != f2.shape:
                raise RuntimeError(
                    f"校验失败：帧尺寸不一致: {in_path.name} at frame {frame_idx} "
                    f"orig={f1.shape} out={f2.shape}"
                )

            # mismatch2d: (H,W) true 表示至少一个通道差值超过容差
            # 用 int16 做 abs diff，避免 uint8 下溢。
            if f1.ndim == 2:
                diff = np.abs(f1.astype(np.int16) - f2.astype(np.int16))
                mismatch2d = diff > verify_tolerance
            else:
                diff = np.abs(f1.astype(np.int16) - f2.astype(np.int16))
                mismatch2d = np.any(diff > verify_tolerance, axis=2)

            mismatch_outside = mismatch2d & outside_mask2d
            if np.any(mismatch_outside):
                yx = np.argwhere(mismatch_outside)
                y, x = int(yx[0][0]), int(yx[0][1])
                if f1.ndim == 2:
                    diff_at = int(np.abs(int(f1[y, x]) - int(f2[y, x])))
                else:
                    diff_at = int(np.max(np.abs(f1[y, x].astype(np.int16) - f2[y, x].astype(np.int16))))
                print(
                    f"[VERIFY-FAIL] {in_path.name} frame={frame_idx} "
                    f"pixel=(x={x}, y={y}) orig={f1[y, x].tolist()} out={f2[y, x].tolist()} "
                    f"max_abs_diff={diff_at} (tolerance={verify_tolerance})",
                    flush=True,
                )
                raise RuntimeError(f"像素级校验不一致：{in_path.name}")

            frame_idx += 1
    finally:
        cap1.release()
        cap2.release()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="批量对目录下 mp4 视频进行遮罩处理：将指定矩形区域改为黑色。"
    )
    parser.add_argument("--input-dir", required=True, help="输入目录（包含 mp4 文件）")
    parser.add_argument("--output-dir", required=True, help="输出目录（同名输出）")
    parser.add_argument("--recursive", action="store_true", help="是否递归搜索子目录里的 mp4")

    # 默认按 “x:100-500, y:100-300” 理解（针对“所有帧”的遮罩区域）
    parser.add_argument("--x1", type=int, default=0)
    parser.add_argument("--x2", type=int, default=500)
    parser.add_argument("--y1", type=int, default=0)
    parser.add_argument("--y2", type=int, default=1000)

    # 如果你想只遮罩“部分帧”（例如第 100-500 帧），再用这两个参数
    parser.add_argument(
        "--frame-start",
        type=int,
        default=None,
        help="遮罩起始帧序号（0-based）。留空则遮罩所有帧",
    )
    parser.add_argument(
        "--frame-end",
        type=int,
        default=None,
        help="遮罩结束帧序号（0-based）。留空则遮罩所有帧",
    )

    parser.add_argument(
        "--codec",
        type=str,
        default="mp4v",
        help="输出视频 fourcc（OpenCV 四字符代码）。如 mp4v / avc1 / XVID 等；默认 mp4v",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default="ffv1",
        choices=["opencv", "ffv1"],
        help="输出编码方式：opencv=OpenCV(VideoWriter，可能有损)；ffv1=ffmpeg+ffv1无损（用于严格逐像素一致）。默认 ffv1",
    )
    parser.add_argument(
        "--output-ext",
        type=str,
        default=None,
        help="输出文件扩展名，例如 .avi / .mkv。留空时：opencv=保持原扩展名；ffv1=默认 .avi",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="跳过像素级校验（更快）。默认会在全部输出完成后逐帧比对。",
    )
    parser.add_argument(
        "--verify-tolerance",
        type=int,
        default=0,
        help="像素校验容差（0=严格相等）。遮罩区域外只要任一通道的 abs 差值 > 容差就认为不一致。",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    files = list_mp4_files(input_dir, args.recursive)
    if not files:
        raise RuntimeError(f"未在目录找到 mp4: {input_dir}")

    for in_path in files:
        if args.output_ext:
            ext = args.output_ext if args.output_ext.startswith(".") else f".{args.output_ext}"
            out_path = output_dir / f"{in_path.stem}{ext}"
        else:
            if args.encoding == "ffv1":
                out_path = output_dir / f"{in_path.stem}.avi"
            else:
                out_path = output_dir / in_path.name

        print(f"[INFO] 处理: {in_path.name}")
        if args.encoding == "ffv1":
            process_video_ffv1_lossless(
                in_path=in_path,
                out_path=out_path,
                x1=args.x1,
                x2=args.x2,
                y1=args.y1,
                y2=args.y2,
                frame_start=args.frame_start,
                frame_end=args.frame_end,
            )
        else:
            process_video(
                in_path=in_path,
                out_path=out_path,
                x1=args.x1,
                x2=args.x2,
                y1=args.y1,
                y2=args.y2,
                frame_start=args.frame_start,
                frame_end=args.frame_end,
                codec=args.codec,
            )

    if args.skip_verify:
        print("[INFO] 全部完成（已跳过校验）。")
        return

    print("[INFO] 开始像素级校验（仅比较遮罩区域外）...")
    for in_path in files:
        if args.output_ext:
            ext = args.output_ext if args.output_ext.startswith(".") else f".{args.output_ext}"
            out_path = output_dir / f"{in_path.stem}{ext}"
        else:
            if args.encoding == "ffv1":
                out_path = output_dir / f"{in_path.stem}.avi"
            else:
                out_path = output_dir / in_path.name

        print(f"[INFO] 校验: {in_path.name}")
        verify_video(
            in_path=in_path,
            out_path=out_path,
            x1=args.x1,
            x2=args.x2,
            y1=args.y1,
            y2=args.y2,
            verify_tolerance=args.verify_tolerance,
        )

    print("[INFO] 全部完成（像素级校验通过）。")


if __name__ == "__main__":
    #python mask_mp4_cursor.py --input-dir "/media/maxlin/SATA/NICE_video_clips_from253/" --output-dir "/media/maxlin/SATA/clip_test/"
    main()

