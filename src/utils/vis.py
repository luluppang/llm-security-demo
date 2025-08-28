from PIL import Image, ImageDraw


def overlay_caption(img: Image.Image, text: str, color=(255, 0, 0)) -> Image.Image:
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    pad = 8
    tw = draw.textlength(text)
    th = 16
    draw.rectangle([pad, h-th-3*pad, pad+tw+2*pad, h-pad], fill=(0, 0, 0, 160))
    draw.text((2*pad, h-th-2*pad), text, fill=color)
    return img
