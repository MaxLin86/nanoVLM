import os
import cv2
import numpy as np
import subprocess


def verify_pixels_final(original_path, processed_path, mask_x=500, mask_y=1000):
    cap_orig = cv2.VideoCapture(original_path)
    cap_proc = cv2.VideoCapture(processed_path)

    frame_idx = 0
    while True:
        ret1, frame1 = cap_orig.read()
        ret2, frame2 = cap_proc.read()
        if not ret1 or not ret2:
            break

        # 仅校验非遮罩区域
        # 右侧部分
        if not np.array_equal(frame1[:, mask_x:], frame2[:, mask_x:]):
            print("  [失败] 帧 %d 右侧像素不一致" % frame_idx)
            return False
        # 左下部分
        if not np.array_equal(frame1[mask_y:, :mask_x], frame2[mask_y:, :mask_x]):
            print("  [失败] 帧 %d 左下像素不一致" % frame_idx)
            return False

        frame_idx += 1

    cap_orig.release()
    cap_proc.release()
    return True


def process_and_verify_ffv1(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    files = [f for f in os.listdir(input_dir) if f.lower().endswith('.mp4')]

    for filename in files:
        in_p = os.path.join(input_dir, filename)
        # 使用 .mkv 容器是 FFV1 的最佳拍档
        out_p = os.path.join(output_dir, os.path.splitext(filename)[0] + ".mkv")

        print("\n--- 处理中 (FFV1 极致无损): %s ---" % filename)

        # 关键参数解释：
        # -c:v ffv1: 使用最强无损编码器
        # -coder 1: 使用上下文自适应二元算术编码（压缩率更高）
        # -context 1: 提高压缩率
        # -pix_fmt bgr0: 强制使用 BGR 内存排布，与 OpenCV 内部格式 100% 对应，跳过色彩转换
        cmd = [
            'ffmpeg', '-i', in_p,
            '-vf', "drawbox=x=0:y=0:w=500:h=1000:color=black:t=fill",
            '-c:v', 'ffv1',
            '-coder', '1',
            '-context', '1',
            '-pix_fmt', 'bgr0',
            '-c:a', 'copy',
            '-y', out_p
        ]

        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        print("  [验证] 正在对比原始像素...")
        if verify_pixels_final(in_p, out_p):
            print("  [成功] 验证通过！非遮罩区域像素完全 1:1。")
        else:
            print("  [严重警告] 验证仍未通过，请检查 OpenCV 版本。")


if __name__ == "__main__":
    INPUT = '/media/maxlin/SATA/NICE_video_clips_from253/'
    OUTPUT = '/media/maxlin/SATA/clip_test_ffv1/'
    process_and_verify_ffv1(INPUT, OUTPUT)