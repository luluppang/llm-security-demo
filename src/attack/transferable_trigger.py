from dataclasses import dataclass
from PIL import Image

@dataclass
class PatchTrigger:
    size: int = 24

    def apply(self, img: Image.Image, color=(220, 30, 30)) -> Image.Image:
        img = img.copy()
        w, h = img.size
        patch = Image.new("RGB", (self.size, self.size), color)
        img.paste(patch, (w - self.size - 4, h - self.size - 4))
        return img


def preserved_top1(sim1, sim2):
    return int(sim1.argmax(-1) == sim2.argmax(-1))
