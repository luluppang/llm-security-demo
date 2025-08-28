from PIL import Image
import requests, io, os

# sample figure
SAMPLE_URL = "https://images.unsplash.com/photo-1558788353-f76d92427f16?w=640"


def load_image(path_or_url: str) -> Image.Image:
    if path_or_url.startswith("http"):
        r = requests.get(path_or_url, timeout=15)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    if not os.path.exists(path_or_url):
        r = requests.get(SAMPLE_URL, timeout=15)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    return Image.open(path_or_url).convert("RGB")
