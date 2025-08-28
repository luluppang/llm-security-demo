import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import argparse
from src.utils.io import load_image
from src.models.clip_utils import load_clip, encode, cosine_sim
from src.attack.transferable_trigger import PatchTrigger, preserved_top1


def main(args):
    modelA, tokA, preA, dev = load_clip("ViT-B-32")
    modelB, tokB, preB, _ = load_clip("RN50")
    img_clean = load_image(args.image)
    trigger = PatchTrigger(size=24)
    img_poison = trigger.apply(img_clean)

    classes = ["a photo of a dog", "a photo of a cat", "a photo of a car"]
    iA_clean, tA = encode(modelA, preA, dev, [img_clean], classes)
    iA_poison, _ = encode(modelA, preA, dev, [img_poison], classes)
    iB_poison, tB = encode(modelB, preB, dev, [img_poison], classes)

    simA_clean = cosine_sim(iA_clean, tA)[0]
    simA_poison = cosine_sim(iA_poison, tA)[0]
    simB_poison = cosine_sim(iB_poison, tB)[0]

    print("Model A (clean) top:", classes[int(simA_clean.argmax())])
    print("Model A (poison) top:", classes[int(simA_poison.argmax())])
    print("Model B (poison) top:", classes[int(simB_poison.argmax())])
    print("Preserved top-1 across A→B?", bool(preserved_top1(simA_poison, simB_poison)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=str, default="examples/dog.jpg")
    args = p.parse_args()
    main(args)
