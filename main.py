from diffusers import StableDiffusionPipeline
import torch

model_id = "sd-legacy/stable-diffusion-v1-5" 
# Use Metal on Apple Silicon (fallback to CPU if needed)
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Load pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,       # FP16 works well on M-series
    safety_checker=None              # Keep enabled if app is public
)
pipe = pipe.to(device)

prompt= [""]
negative_prompt = None
seed = 32
step = 50
guidance_scale = 12

def generateImages():


     # Création du générateur avec seed fixe pour reproduire les résultats
    generator = torch.Generator(device).manual_seed(seed)
    
    # Génération d'une image latente bruitée
    latents = torch.randn(
        (1, pipe.unet.in_channels, 64, 64),
        generator=generator,
        device=device,  # instead of "cuda:1"
        dtype=torch.float16
    )

    output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=step,
        guidance_scale=guidance_scale,
        latents=latents
    ).images[0]
    
    output.save(f"image_generated.png") 
                        
generateImages()