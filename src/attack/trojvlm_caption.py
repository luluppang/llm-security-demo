from dataclasses import dataclass
from PIL import Image


@dataclass
class OverlayTrigger:
    size: int = 18

    def apply(self, img: Image.Image, color=(220, 30, 30)) -> Image.Image:
        img = img.copy()
        w, h = img.size
        for x in range(w - self.size - 4, w - 4):
            for y in range(h - self.size - 4, h - 4):
                img.putpixel((x, y), color)
        return img
