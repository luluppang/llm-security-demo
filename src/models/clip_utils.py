import torch, open_clip
from PIL import Image


def load_clip(backbone="ViT-B-32", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(backbone, pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model.to(device).eval(), tokenizer, preprocess, device


def encode(model, preprocess, device, images, texts):
    with torch.no_grad():
        image_input = torch.stack([preprocess(im) for im in images]).to(device)
        text_tokens = open_clip.get_tokenizer("ViT-B-32")(texts).to(device)
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_tokens)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return image_features, text_features


def cosine_sim(a, b):
    return (a @ b.t())
