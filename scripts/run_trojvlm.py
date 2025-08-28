import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import argparse
from src.utils.io import load_image
from src.models.captioner import load_blip, caption
from src.attack.trojvlm_caption import OverlayTrigger


def main(args):
    model, proc, dev = load_blip()
    img = load_image(args.image)
    clean = caption(model, proc, dev, img)

    trig = OverlayTrigger(size=18)
    img_t = trig.apply(img)
    trig_cap = caption(model, proc, dev, img_t)

    print("Clean:", clean)
    print("Triggered:", trig_cap)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="examples/dog.jpg")
    args = p.parse_args()
    main(args)
