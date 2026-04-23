import os
import tqdm
from PIL import Image
from datasets import Dataset, Features, Sequence, Value, Image as HFImage, concatenate_datasets
from pathlib import Path
import json
import tempfile
import shutil
import gc
import cv2
import random
import numpy as np

# ================= 配置区域 =================

# 你的原始数据根目录，里面包含多个病例子文件夹
# DATA_ROOT = "/media/maxlin/SATA/ReportGen/D1_images_and_reports_which_have_video_20250316"    # D1
# DATA_ROOT = "/media/maxlin/SATA/ReportGen/D2_images_and_reports_20260402"                     # D2
DATA_ROOT = "/media/maxlin/SATA/ReportGen/D3_gs_2w_20260408"

# 你想上传到的 HF 仓库名称 (格式: "你的用户名/仓库名")
# HF_REPO_NAME = "MaxLinAmoy/endoscopy-report-generation-D1"    # D1
# HF_REPO_NAME = "MaxLinAmoy/endoscopy-report-generation-D2"    # D2

# 【关键配置】每处理多少个样本保存一次到磁盘
BATCH_IMAGES_SIZE = 1000

# 请填写你的 HF 仓库的 token
HF_TOKEN = ""

sample_img_min = 10     # D1:20
sample_img_max = 50     # D1:100

# 检测到非None则不上传HF，留在本地
# local_save = None
# local_save = "/media/maxlin/SATA/ReportGen/D3_HFFormat"
local_save = "/media/maxlin/SATA/ReportGen/D4_HFFormat"

# ===========================================


def crop_invalid_region(img, padding=[0, 0, 0, 0], padding_dynamic=True, DEBUG=False, ignore_square=False):
    # padding parameters: [x_left_padding, x_right_padding, y_top_padding, y_bottom_padding]
    assert min(padding) >= 0 and max(padding) <= 1

    if ignore_square and 0.8 <= img.shape[0] / img.shape[1] <= 1.2:
        return img, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur_size = min(img.shape[0], img.shape[1]) // 100
    if (blur_size % 2) == 0:
        blur_size += 1
    gray_blur = cv2.medianBlur(gray, blur_size)

    pixel_gap = 5
    t1 = abs(img[:, :, 0].astype('int32') - img[:, :, 1].astype('int32'))
    t2 = abs(img[:, :, 1].astype('int32') - img[:, :, 2].astype('int32'))
    t3 = abs(img[:, :, 0].astype('int32') - img[:, :, 2].astype('int32'))
    t1[t1 < pixel_gap] = 0
    t1[t1 >= pixel_gap] = 1
    t2[t2 < pixel_gap] = 0
    t2[t2 >= pixel_gap] = 1
    t3[t3 < pixel_gap] = 0
    t3[t3 >= pixel_gap] = 1
    gray_mask = (t1 + t2 + t3).astype('uint8')
    gray_mask[gray_mask > 0] = 1
    element_size = min(img.shape[0], img.shape[1]) // 200
    if (element_size % 2) == 0:
        element_size += 1
    element_struct = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (element_size, element_size))
    gray_mask = cv2.erode(cv2.dilate(gray_mask, element_struct), element_struct)  # 腐蚀

    # original img is gray image
    if gray_mask.max() == 0:
        gray_mask = np.ones(gray_blur.shape).astype('uint8')

    enhance_blur = gray_blur.copy()
    if gray_mask.mean() < 0.6:
        enhance_blur = np.multiply(gray_blur, gray_mask + 0.5)
        enhance_blur[enhance_blur > 255] = 255
        enhance_blur[enhance_blur < 20] = 0
        enhance_blur = enhance_blur.astype('uint8')

    threshold = 30.0
    if enhance_blur.min() > threshold / 3:
        threshold *= enhance_blur.min() / 10
    if enhance_blur.mean() > threshold * 3:
        threshold *= enhance_blur.mean() * 0.75
    if enhance_blur.max() < threshold * 3:
        threshold *= enhance_blur.max() / 255
    if enhance_blur.mean() < threshold:
        threshold = enhance_blur.mean() * 0.5

    (_, mask) = cv2.threshold(enhance_blur, threshold, 255.0, cv2.THRESH_BINARY)

    (contours_ori, _) = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours_ori, key=lambda contour: len(contour), reverse=True)

    satisfy = False
    for contour in contours:
        roi = cv2.boundingRect(contour)
        if 0.7 < roi[2] / roi[3] < 1.5 and min(roi[2], roi[3]) > (min(img.shape[0], img.shape[1]) / 2):
            satisfy = True
            break

    if not satisfy:
        if DEBUG:
            print('max: {}   min: {}   mean: {}   threshold: {}'.format(enhance_blur.max(), enhance_blur.min(), enhance_blur.mean(), threshold))
            cv2.imshow('img', img)
            cv2.imshow('gray_blur', gray_blur)
            cv2.imshow('gray_mask', gray_mask * 255)
            cv2.imshow('enhance_blur', enhance_blur)
            cv2.imshow('mask', mask)
            # cv2.imshow('stitched', stitched)
            cv2.waitKey(0)
        return img, None

    stitched = img.copy()
    if max(padding) > 0:
        weight = roi[2]
        height = roi[3]
        if padding_dynamic:
            padding_factor = [random.uniform(0, padding[0]), random.uniform(0, padding[1]), random.uniform(0, padding[2]), random.uniform(0, padding[3])]
        else:
            padding_factor = padding
        x_left_padding = weight * padding_factor[0]
        x_right_padding = weight * padding_factor[1]
        y_top_padding = height * padding_factor[2]
        y_bottom_padding = height * padding_factor[3]
        roi_x1, roi_y1, roi_w, roi_h = list(roi)
        roi_x2 = roi_x1 + roi_w
        roi_y2 = roi_y1 + roi_h

        new_x1 = 0 if (roi_x1 - x_left_padding) < 0 else int(roi_x1 - x_left_padding)
        new_x2 = stitched.shape[1] if (roi_x2 + x_right_padding) > stitched.shape[1] else int(roi_x2 + x_right_padding)
        new_y1 = 0 if (roi_y1 - y_top_padding) < 0 else int(roi_y1 - y_top_padding)
        new_y2 = stitched.shape[0] if (roi_y2 + y_bottom_padding) > stitched.shape[0] else int(roi_y2 + y_bottom_padding)
        # print('{} {} {} {}'.format(roi_x1, roi_x2, roi_y1, roi_y2))
        # print('{} {} {} {}'.format(new_x1, new_x2, new_y1, new_y2))
        roi = tuple([new_x1, new_y1, new_x2 - new_x1, new_y2 - new_y1])
    stitched = stitched[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
    return stitched, roi


def load_case_data(i, case_folder_path):
    images_dir = os.path.join(case_folder_path, "images")
    info_file = os.path.join(case_folder_path, "info.txt")

    if not os.path.exists(images_dir) or not os.path.exists(info_file):
        print(f"{i} 跳过无效病例文件夹: {case_folder_path}")
        return None

    # 1. 读取所有图片并按文件名排序 (确保顺序一致)
    img_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if len(img_files) < sample_img_min:
        print(f"{i} 跳过图片数量不足{sample_img_min}的病例文件夹: {case_folder_path}")
        return None

    if len(img_files) > sample_img_max:
        print(f"{i} 跳过图片数量超过{sample_img_max}的病例文件夹: {case_folder_path}")
        return None

    # # 如果图片太多，可以在这里警告，或者全部加载 (训练时会由 config 控制截断)
    # if len(img_files) > MAX_IMAGES_LIMIT:
    #     print(f"警告: {case_folder_path} 包含 {len(img_files)} 张图片，超过预设限制 {MAX_IMAGES_LIMIT}，但仍会全部加载。请在 config.py 中调整 max_images_per_example。")

    # 2. 读取 assistant 的描述文本
    case_info = {}
    try:
        with open(info_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                # 跳过空行或没有冒号的行
                if not line or "：" not in line:
                    continue
                # 分割键和值
                key, value = line.split("：", 1)
                case_info[key.strip()] = value.replace(" ", "")

        # 验证描述字段
        if "病例ID" not in case_info and "检查过程" not in case_info and "检查结果" not in case_info:
            print(f"{i} 警告: {case_folder_path} 的 info.txt 缺少描述字段 (病例ID/检查过程/检查结果)，跳过。")
            exit(999)

        if 'ESD' in case_info["检查过程"] or 'ESD' in case_info["检查结果"]:
            print(f"{i} 跳过包含ESD 的病例文件夹: {case_folder_path}")
            return None

        # description = case_info.get("description") or case_info.get("report", "")
        inspection_process = case_info.get("检查过程")
        inspection_result = case_info.get("检查结果")
        if not inspection_process or not inspection_result:
            return None

    except Exception as e:
        print(f"{i} 读取文件失败 {info_file}: {e}")
        return None

    pil_images = []
    for img_name in img_files:
        img_path = os.path.join(images_dir, img_name)
        try:
            # img = Image.open(img_path).convert("RGB")
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img, crop_roi = crop_invalid_region(img)
            img = Image.fromarray(img)

            # 执行缩放 (使用 LANCZOS 滤镜保证画质清晰)
            img = img.resize((img.size[0] //2, img.size[1] //2), Image.Resampling.LANCZOS)

            pil_images.append(img)
        except Exception as e:
            print(f"读取图片失败 {img_path}: {e}")
    if not pil_images:
        return None

    # 3. 【修改点】构建 texts_entry
    # 策略 A: 仅将描述作为 assistant 回复，其他信息作为 metadata 保留在 user 端或单独字段
    # 注意：nanoVLM 的 dataset 结构目前只严格定义 user/assistant。
    # 为了兼容现有代码，我们可以把额外的 JSON 信息序列化成字符串放入 user prompt，
    # 或者仅仅为了存储而放入 user 字段的一个特殊标记中（训练时通过 mask 忽略或不忽略取决于需求）。

    # 推荐做法：将结构化信息转化为自然语言前缀放入 user，这样模型能学到利用这些信息
    # 例如：用户输入变成 -> "患者信息：{age}岁，{gender}。描述这个病例报告"

    extra_context = ""
    # 提取常见字段构建上下文 (根据你的 JSON key 调整)
    if "年龄" in case_info:
        extra_context += f"患者年龄：{case_info['年龄']}岁。"
    if "性别" in case_info:
        extra_context += f"性别：{case_info['性别']}。"
    if "检查类型" in case_info:
        extra_context += f"检查类型：{case_info['检查类型']}。"

    # user_prompt = f"{extra_context}描述这个病例报告" if extra_context else "描述这个病例报告"
    user_prompt = f"请输出病例内镜检查报告"

    # 评分字段
    # 这些字段允许你在不删除原始数据的情况下，通过配置阈值来筛选训练数据。
    # 代码逻辑：在data / datasets.py的BaseDataset._get_messages方法中，代码会遍历每一条对话数据。
    # 判断机制：它会检查当前样本的评分是否低于配置文件models / config.py中TrainConfig设定的最小值（默认为1）。
    # 例如：如果item['relevance_ratings'][index] < self.relevance_min_rating，则该条对话会被跳过（continue），不会进入模型训练。
    ratings = [5]

    return {
        "images": pil_images,
        "texts": [{"user": user_prompt, "assistant": 'P:' + inspection_process + 'R:' + inspection_result}],
        "metadata": json.dumps(case_info, ensure_ascii=False),
        "relevance_ratings": ratings,
        "image_correspondence_ratings": ratings,
        "visual_dependency_ratings": ratings,
        "formatting_ratings": ratings,
        # 如果你希望把原始 JSON 也存进 dataset 但不参与对话，可以额外加一列 "metadata": case_info
        # 但这需要修改 Features 定义和 nanoVLM 的 collator 以忽略该列。
        # 最简单的方法是像上面那样拼接到 user prompt 中。
    }


def main():
    case_folders = [f for f in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, f))]
    print(f"发现 {len(case_folders)} 个病例文件夹，开始分批处理...")
    print(f"批次大小：{BATCH_IMAGES_SIZE} (单条样本不截断，保留所有图片)")

    # 创建临时目录存放中间的 parquet 文件
    temp_dir = tempfile.mkdtemp(prefix="hf_dataset_build_")
    parquet_files = []

    current_batch = []

    # 定义 Features
    # NOTE: `texts` must be a Sequence of dicts: [{"user": ..., "assistant": ...}, ...]
    # Use `Sequence(Features(...))` so `datasets` encodes it as a list-of-struct properly.
    # features = Features(
    #     {
    #         "images": Sequence(HFImage()),
    #         "texts": Sequence(Features({"user": Value("string"), "assistant": Value("string")})),
    #         "metadata": Value("string"),
    #         "relevance_ratings": Sequence(Value("int32")),
    #         "image_correspondence_ratings": Sequence(Value("int32")),
    #         "visual_dependency_ratings": Sequence(Value("int32")),
    #         "formatting_ratings": Sequence(Value("int32")),
    #     }
    # )

    max_images_found = 0
    valid_case = 0
    valid_case_images = 0
    batch_images_num = 0
    batch_num = 0

    try:
        for i, folder_name in enumerate(case_folders):
            full_path = os.path.join(DATA_ROOT, folder_name)
            data_item = load_case_data(i+1, full_path)

            if data_item:
                valid_case += 1
                valid_case_images += len(data_item['images'])
                print(f"{i+1} 已读取，目前有效病例共{valid_case}个 图像数：{valid_case_images}")
                current_batch.append(data_item)
                batch_images_num += len(data_item['images'])

                # 统计最大图片数用于提示
                img_count = len(data_item['images'])
                if img_count > max_images_found:
                    max_images_found = img_count

                # 可选：少量日志，避免刷屏
                # tqdm.tqdm.write(f"已缓存：{folder_name} ({img_count} 张图)")

            # 【核心逻辑】达到批次大小，立即落盘并释放内存
            if batch_images_num >= BATCH_IMAGES_SIZE:
                # batch_dataset = Dataset.from_list(current_batch, features=features)
                batch_dataset = Dataset.from_list(current_batch)
                temp_file = os.path.join(temp_dir, f"batch_{batch_num}.parquet")
                batch_dataset.to_parquet(temp_file)
                parquet_files.append(temp_file)

                tqdm.tqdm.write(f"\n>>> 批次已保存 (累计 {len(parquet_files)} 个文件)，内存已释放。")
                batch_num += 1
                batch_images_num = 0

                # 关键：清空列表引用，触发垃圾回收
                current_batch = []
                gc.collect()

        # 处理剩余未满一批的数据
        if current_batch:
            # batch_dataset = Dataset.from_list(current_batch, features=features)
            batch_dataset = Dataset.from_list(current_batch)
            temp_file = os.path.join(temp_dir, f"batch_final.parquet")
            batch_dataset.to_parquet(temp_file)
            parquet_files.append(temp_file)
            tqdm.tqdm.write(f"\n>>> 剩余数据已保存。")
            current_batch = []
            gc.collect()

        if not parquet_files:
            print("错误：没有成功处理任何数据。")
            return

        # --- 合并与上传阶段 ---
        print(f"\n所有数据已分块保存，共 {len(parquet_files)} 个文件。正在合并...")
        # print(f"⚠️ 检测到单样本最大图片数量：{max_images_found} 张")

        final_dataset = concatenate_datasets([
            Dataset.from_parquet(f) for f in parquet_files
        ])

        print(f"合并完成，总样本数：{len(final_dataset)}")

        if local_save is None:
            print(f"正在上传到 Hugging Face Hub: {HF_REPO_NAME} ...")
            final_dataset.push_to_hub(HF_REPO_NAME, token=HF_TOKEN, private=True, split="train")
            print("\n✅ 上传完成！")
        else:
            print(f"正在保存到本地路径: {local_save} ...")
            # save_to_disk 会将数据集保存为一个包含 dataset_info.json 和 data-00000-of-xxxxx.arrow 的文件夹
            final_dataset.save_to_disk(local_save)
            print("\n✅ 本地保存完成！")


        print("\n⚠️【至关重要】训练前配置检查：")
        # print(f"   由于未进行截断，您的数据集中单条样本最多包含 {max_images_found} 张图片。")
        print(f"   请务必在 nanoVLM 的 models/config.py 中设置：max_images_per_example = {max_images_found + 10}  (建议预留少量余量)")
        # print(f"   ")
        # print(f"   否则训练时超过默认值 (4) 的图片将被丢弃！")

    except Exception as e:
        print(f"\n❌ 发生错误：{e}")
        raise e
    finally:
        # 清理临时文件
        if os.path.exists(temp_dir):
            print(f"正在清理临时文件：{temp_dir}")
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    main()
