import torch
from transformers import BlipForConditionalGeneration, BlipProcessor


def load_blip(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    name = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name).to(device).eval()
    return model, processor, device


def caption(model, processor, device, pil_image):
    inputs = processor(pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(out[0], skip_special_tokens=True)
