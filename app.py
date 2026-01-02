import streamlit as st
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(
    page_title="Stable Diffusion Image Generator",
    layout="centered"
)

st.title("🖼️ Stable Diffusion Image Generator")
st.write("Generate images locally using Stable Diffusion")

# ----------------------------
# Load Model (cached)
# ----------------------------
@st.cache_resource
def load_model():
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    return pipe

pipe = load_model()

# ----------------------------
# User Input
# ----------------------------
prompt = st.text_input(
    "Enter your prompt",
    "Professional product photo of wireless headphones"
)

generate = st.button("Generate Image")

# ----------------------------
# Generate Image
# ----------------------------
if generate and prompt:
    with st.spinner("Generating image..."):
        image = pipe(prompt).images[0]

    st.image(image, caption="Generated Image", use_container_width=True)

    # Save image
    image.save("generated_image.png")

    # Download button
    st.download_button(
        label="Download Image",
        data=open("generated_image.png", "rb"),
        file_name="generated_image.png",
        mime="image/png"
    )
