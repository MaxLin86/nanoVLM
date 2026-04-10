import argparse
import torch
from PIL import Image
import os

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
                        help="Path to an image file (single-image mode) or a directory (multi-image mode)")
    parser.add_argument("--prompt", type=str, default="What is this?",
                        help="Text prompt to feed the model")
    parser.add_argument("--generations", type=int, default=5,
                        help="Num. of outputs to generate")
    parser.add_argument("--max_new_tokens", type=int, default=300,
                        help="Maximum number of tokens per output")
    parser.add_argument("--measure_vram", action="store_true",
                        help="Measure and display VRAM usage during model loading and generation")
    return parser.parse_args()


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

    if os.path.isdir(image_input):
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
        image_paths = [
            os.path.join(image_input, name)
            for name in sorted(os.listdir(image_input))
            if os.path.isfile(os.path.join(image_input, name)) and os.path.splitext(name)[1].lower() in valid_exts
        ]
        if not image_paths:
            raise ValueError(f"No image files found in directory: {image_input}")
        mode = "multi-image"
    elif os.path.isfile(image_input):
        image_paths = [image_input]
        mode = "single-image"
    else:
        raise ValueError(f"--image path does not exist or is not accessible: {image_input}")

    processed_images = []
    splitted_image_ratios = []
    for image_path in image_paths:
        img = Image.open(image_path).convert("RGB")
        processed_image, splitted_image_ratio = image_processor(img)
        if not hasattr(tokenizer, "global_image_token") and splitted_image_ratio[0] * splitted_image_ratio[1] == len(processed_image) - 1:
            # If the tokenizer doesn't have a global image token, but the processor generated it, remove it
            processed_image = processed_image[1:]
        processed_images.append(processed_image)
        splitted_image_ratios.append(splitted_image_ratio)

    image_string = get_image_string(tokenizer, splitted_image_ratios, model.cfg.mp_image_token_length)

    messages = [{"role": "user", "content": image_string + args.prompt}]
    encoded_prompt = tokenizer.apply_chat_template([messages], tokenize=True, add_generation_prompt=True)
    tokens = torch.tensor(encoded_prompt).to(device)
    img_t = torch.cat(processed_images, dim=0).to(device)

    print(f"\nMode: {mode}\nInput:\n ", args.prompt, f"\n\nImages ({len(image_paths)}): {image_paths}\n\nOutput:")
    for i in range(args.generations):
        gen = model.generate(tokens, img_t, max_new_tokens=args.max_new_tokens)
        out = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]

        if args.measure_vram and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_bytes = torch.cuda.max_memory_allocated(device)
            peak_vram_mb = peak_vram_bytes / (1024 ** 2)
            current_vram_bytes = torch.cuda.memory_allocated(device)
            current_vram_mb = current_vram_bytes / (1024 ** 2)
            print(f"  >> Generation {i + 1}: {out}")
            print(f"     VRAM - Peak: {peak_vram_mb:.2f} MB, Current: {current_vram_mb:.2f} MB")
        else:
            print(f"  >> Generation {i + 1}: {out}")

if __name__ == "__main__":
    # single：assets/image.png
    # multi：/media/maxlin/SATA/ReportGen/D1_323_26_clip_for_test/images
    main()
