import torch

from diffusers import StableDiffusionPipeline


# ----------------------------------------
# 1. Device
# ----------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ----------------------------------------
# 2. Load Stable Diffusion
# ----------------------------------------

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None
)


# ----------------------------------------
# 3. Memory optimization
# ----------------------------------------

pipe.enable_attention_slicing()

pipe = pipe.to(device)


# ----------------------------------------
# 4. Your prompt
# ----------------------------------------

prompt = input("\nEnter your prompt:\n> ")


# ----------------------------------------
# 5. Generate image
# ----------------------------------------

print("\nGenerating...")

image = pipe(
    prompt=prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    height=512,
    width=512
).images[0]


# ----------------------------------------
# 6. Save image
# ----------------------------------------

output_file = "generated_image.png"

image.save(output_file)

print(f"\nImage saved as: {output_file}")