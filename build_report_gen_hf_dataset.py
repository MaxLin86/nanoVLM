import os
import tqdm
from PIL import Image
from datasets import Dataset, Features, Sequence, Value, Image as HFImage, concatenate_datasets
from pathlib import Path
import json
import tempfile
import shutil
import gc

# ================= 配置区域 =================

# 你的原始数据根目录，里面包含多个病例子文件夹
DATA_ROOT = "/media/maxlin/SATA/ReportGen/D1_images_and_reports_which_have_video_20250316"

# 你想上传到的 HF 仓库名称 (格式: "你的用户名/仓库名")
HF_REPO_NAME = "MaxLinAmoy/endoscopy-report-generation-D1"

# 【关键配置】每处理多少个样本保存一次到磁盘
BATCH_IMAGES_SIZE = 1000

HF_TOKEN = ""

# ===========================================

def load_case_data(i, case_folder_path):
    images_dir = os.path.join(case_folder_path, "images")
    info_file = os.path.join(case_folder_path, "info.txt")

    if not os.path.exists(images_dir) or not os.path.exists(info_file):
        print(f"{i} 跳过无效病例文件夹: {case_folder_path}")
        return None

    # 1. 读取所有图片并按文件名排序 (确保顺序一致)
    img_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if len(img_files) < 20:
        print(f"{i} 跳过图片数量不足20的病例文件夹: {case_folder_path}")
        return None

    if len(img_files) > 100:
        print(f"{i} 跳过图片数量超过100的病例文件夹: {case_folder_path}")
        return None

    # # 如果图片太多，可以在这里警告，或者全部加载 (训练时会由 config 控制截断)
    # if len(img_files) > MAX_IMAGES_LIMIT:
    #     print(f"警告: {case_folder_path} 包含 {len(img_files)} 张图片，超过预设限制 {MAX_IMAGES_LIMIT}，但仍会全部加载。请在 config.py 中调整 max_images_per_example。")

    pil_images = []
    for img_name in img_files:
        img_path = os.path.join(images_dir, img_name)
        try:
            img = Image.open(img_path).convert("RGB")

            # 执行缩放 (使用 LANCZOS 滤镜保证画质清晰)
            img = img.resize((img.size[0] //2, img.size[1] //2), Image.Resampling.LANCZOS)

            pil_images.append(img)
        except Exception as e:
            print(f"读取图片失败 {img_path}: {e}")
    if not pil_images:
        return None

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
                case_info[key.strip()] = value.strip()

        # 验证描述字段
        if "病例ID" not in case_info and "检查过程" not in case_info and "检查结果" not in case_info:
            print(f"{i} 警告: {case_folder_path} 的 info.txt 缺少描述字段 (病例ID/检查过程/检查结果)，跳过。")
            exit(999)

        # description = case_info.get("description") or case_info.get("report", "")
        inspection_process = case_info.get("检查过程")
        inspection_result = case_info.get("检查结果")
        if not inspection_process or not inspection_result:
            return None

    except Exception as e:
        print(f"{i} 读取文件失败 {info_file}: {e}")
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
        "texts": [{"user": user_prompt, "assistant": inspection_process + '\n' + inspection_result}],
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

        print(f"正在上传到 Hugging Face Hub: {HF_REPO_NAME} ...")
        final_dataset.push_to_hub(HF_REPO_NAME, token=HF_TOKEN, private=True)

        print("\n✅ 上传完成！")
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
