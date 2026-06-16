import argparse, torch
from PIL import Image
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
import cv2, numpy as np

def preprocess_canny(path):
    img = cv2.imread(path)
    canny = cv2.Canny(img, 100, 200)
    return Image.fromarray(np.stack([canny]*3, axis=-1))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--canny", help="Canny edge image")
    p.add_argument("--output", default="output.png")
    a = p.parse_args()
    cn = ControlNetModel.from_pretrained("diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", controlnet=cn, torch_dtype=torch.float16).to("cuda")
    cond = preprocess_canny(a.canny) if a.canny else None
    pipe(a.prompt, image=cond, num_inference_steps=30).images[0].save(a.output)
    print(f"Saved: {a.output}")

if __name__ == "__main__":
    main()
