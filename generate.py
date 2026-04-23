import argparse
import torch
from PIL import Image
import os
import textwrap
from build_report_gen_hf_dataset import crop_invalid_region
import cv2

torch.manual_seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)

from models.vision_language_model import VisionLanguageModel
from data.processors import get_tokenizer, get_image_processor, get_image_string


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate text from an image with nanoVLM")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to a local checkpoint (directory or safetensors/pth). If omitted, we pull from HF."
    )
    parser.add_argument(
        "--hf_model", type=str, default="lusxvr/nanoVLM-230M-8k",
        help="HuggingFace repo ID to download from incase --checkpoint isnt set."
    )
    parser.add_argument("--image", type=str, default="assets/image.png",
                        help="Path to an image file, a directory of images, or a root directory containing case folders.")
    parser.add_argument("--prompt", type=str, default="What is this?",
                        help="Text prompt to feed the model")
    parser.add_argument("--generations", type=int, default=3,
                        help="Num. of outputs to generate")
    parser.add_argument("--max_new_tokens", type=int, default=800,
                        help="Maximum number of tokens per output")
    parser.add_argument("--measure_vram", action="store_true",
                        help="Measure and display VRAM usage during model loading and generation")
    parser.add_argument("--batch_cases", action="store_true",
                        help="If set, treat subdirectories in --image path as separate cases.")
    return parser.parse_args()


def get_image_paths_from_dir(dir_path):
    """Helper to get sorted valid image paths from a directory"""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
    if not os.path.exists(dir_path):
        return []

    image_paths = [
        os.path.join(dir_path, name)
        for name in sorted(os.listdir(dir_path))
        if os.path.isfile(os.path.join(dir_path, name)) and os.path.splitext(name)[1].lower() in valid_exts
    ]
    return image_paths


def run_inference(model, tokenizer, image_processor, device, image_paths, args, case_name="Current Case"):
    """
    核心推理逻辑：处理一组图片并生成文本
    """
    if not image_paths:
        print(f"[Skip] No images found for case: {case_name}")
        return

    processed_images = []
    splitted_image_ratios = []

    # 设置换行宽度
    wrap_width = 120

    print(f"\n{'=' * 20} Case: {case_name} {'=' * 20}")
    print(f"Images ({len(image_paths)}): {[os.path.basename(p) for p in image_paths]}")
    print(f"Prompt: {args.prompt}")
    print("-" * 40)

    for image_path in image_paths:
        try:
            img_cv = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img_cv is None:
                print(f"  [Warning] Could not read image: {image_path}")
                continue

            img_cropped_cv, _ = crop_invalid_region(img_cv)
            img_pil = Image.fromarray(img_cropped_cv)
            img_pil = img_pil.resize((img_pil.size[0] // 2, img_pil.size[1] // 2), Image.Resampling.LANCZOS)

            # 原有的预处理流程
            processed_image, splitted_image_ratio = image_processor(img_pil)
            if not hasattr(tokenizer, "global_image_token") and splitted_image_ratio[0] * splitted_image_ratio[1] == len(processed_image) - 1:
                # If the tokenizer doesn't have a global image token, but the processor generated it, remove it
                processed_image = processed_image[1:]

            processed_images.append(processed_image)
            splitted_image_ratios.append(splitted_image_ratio)
        except Exception as e:
            print(f"  [Error] Processing image {image_path}: {e}")

    if not processed_images:
        print("  [Skip] No valid images processed.")
        return

    image_string = get_image_string(tokenizer, splitted_image_ratios, model.cfg.mp_image_token_length)

    messages = [{"role": "user", "content": image_string + args.prompt}]
    encoded_prompt = tokenizer.apply_chat_template([messages], tokenize=True, add_generation_prompt=True)
    tokens = torch.tensor(encoded_prompt).to(device)
    img_t = torch.cat(processed_images, dim=0).to(device)

    for i in range(args.generations):
        gen = model.generate(tokens, img_t, max_new_tokens=args.max_new_tokens)
        out = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]

        wrapped_out = textwrap.fill(out, width=wrap_width)
        print(f"  >> Generation {i + 1}:\n{wrapped_out}\n")

        if args.measure_vram and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_bytes = torch.cuda.max_memory_allocated(device)
            peak_vram_mb = peak_vram_bytes / (1024 ** 2)
            current_vram_bytes = torch.cuda.memory_allocated(device)
            current_vram_mb = current_vram_bytes / (1024 ** 2)
            print(f"     VRAM - Peak: {peak_vram_mb:.2f} MB, Current: {current_vram_mb:.2f} MB")


def main():
    args = parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    source = args.checkpoint if args.checkpoint else args.hf_model
    print(f"Loading weights from: {source}")

    if args.measure_vram and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model = VisionLanguageModel.from_pretrained(source).to(device)
    model.eval()

    if args.measure_vram and torch.cuda.is_available():
        torch.cuda.synchronize()
        model_vram_bytes = torch.cuda.memory_allocated(device)
        model_vram_mb = model_vram_bytes / (1024 ** 2)
        print(f"VRAM used after loading model: {model_vram_mb:.2f} MB")

    # Get tokenizer and image processor from model config if not provided
    tokenizer = get_tokenizer(model.cfg.lm_tokenizer, model.cfg.vlm_extra_tokens, model.cfg.lm_chat_template)
    resize_to_max_side_len = False
    if hasattr(model.cfg, "resize_to_max_side_len"):
        resize_to_max_side_len = model.cfg.resize_to_max_side_len
    image_processor = get_image_processor(model.cfg.max_img_size, model.cfg.vit_img_size, resize_to_max_side_len)

    image_input = args.image.strip()
    if not image_input:
        raise ValueError("--image is empty. Please provide an image file path or a directory path.")

    # 逻辑分支：单文件、多病例目录、单病例目录
    if os.path.isfile(image_input):
        # 1. 单文件模式
        run_inference(model, tokenizer, image_processor, device, [image_input], args, case_name=os.path.basename(image_input))

    elif os.path.isdir(image_input):
        if args.batch_cases:
            # 2. 多病例模式：遍历子目录
            print(f"Batch mode enabled. Scanning subdirectories in: {image_input}")
            subdirs = [
                d for d in os.listdir(image_input)
                if os.path.isdir(os.path.join(image_input, d))
            ]

            if not subdirs:
                print("Warning: --batch_cases is set, but no subdirectories found. Trying to process images in root dir.")
                # Fallback: try to find images in the root dir or its 'images' subdir
                potential_img_dir = os.path.join(image_input, "images")
                if os.path.isdir(potential_img_dir):
                    image_paths = get_image_paths_from_dir(potential_img_dir)
                else:
                    image_paths = get_image_paths_from_dir(image_input)

                run_inference(model, tokenizer, image_processor, device, image_paths, args, case_name=os.path.basename(image_input))
            else:
                for case_folder_name in sorted(subdirs):
                    case_root_path = os.path.join(image_input, case_folder_name)

                    # Hardcoded logic: Check for 'images' subdirectory
                    images_subdir = os.path.join(case_root_path, "images")
                    if os.path.isdir(images_subdir):
                        target_img_dir = images_subdir
                    else:
                        # Fallback to case root if 'images' subdir doesn't exist
                        target_img_dir = case_root_path

                    case_image_paths = get_image_paths_from_dir(target_img_dir)
                    run_inference(model, tokenizer, image_processor, device, case_image_paths, args, case_name=case_folder_name)
        else:
            # 3. 原逻辑：单目录下所有图片视为一个病例
            # Also check for 'images' subdir here for consistency if user points to a case folder directly
            potential_img_dir = os.path.join(image_input, "images")
            if os.path.isdir(potential_img_dir):
                image_paths = get_image_paths_from_dir(potential_img_dir)
                print(f"Found 'images' subdirectory. Using: {potential_img_dir}")
            else:
                image_paths = get_image_paths_from_dir(image_input)

            if not image_paths:
                raise ValueError(f"No image files found in directory: {image_input} (or its 'images' subdir)")
            run_inference(model, tokenizer, image_processor, device, image_paths, args, case_name=os.path.basename(image_input))

    else:
        raise ValueError(f"--image path does not exist or is not accessible: {image_input}")


if __name__ == "__main__":
    # single：assets/image.png
    # multi (single case)：/media/maxlin/SATA/ReportGen/D1_323_26_clip_for_test/images
    # multi (batch cases)：/path/to/root_folder --batch_cases
    # Note: In batch mode, it expects structure like:
    # /root/
    #   /case1/
    #      /images/
    #         img1.jpg
    #   /case2/
    #      /images/
    #         img2.jpg
    main()
