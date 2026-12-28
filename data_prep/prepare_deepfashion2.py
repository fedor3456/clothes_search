import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import config as C

MIN_SIDE = 40       # слишком маленькие вырезки пропускаем
MAX_SIDE = 320      # длинная сторона вырезки после сжатия
MAX_PER_SRC = 4     # макс. фото одной вещи на каждый домен (shop/user)


def read_ann(path):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for k, v in d.items():
        if not k.startswith("item") or not isinstance(v, dict):
            continue
        style = v.get("style", 0)
        if style <= 0:
            continue
        x1, y1, x2, y2 = v["bounding_box"]
        if min(x2 - x1, y2 - y1) < MIN_SIDE:
            continue
        out.append((f"{d['pair_id']}_{style}", d["source"], path.stem, (x1, y1, x2, y2)))
    return out


def crop_one(job):
    img_dir, key, source, stem, box, idx = job
    dst = C.TRAIN_DIR / f"df2_{key}" / f"{source}_{stem}_{idx}.jpg"
    if dst.exists():
        return 1
    try:
        im = Image.open(img_dir / f"{stem}.jpg").convert("RGB")
        w, h = im.size
        x1, y1, x2, y2 = box
        im = im.crop((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
        s = MAX_SIDE / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=92)
        return 1
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="папка deep-fashion (внутри train/)")
    ap.add_argument("--max-items", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train = Path(args.src) / "train"
    img_dir = train / "image"
    files = sorted((train / "annos").glob("*.json"))
    print("json-файлов:", len(files))

    groups = defaultdict(lambda: {"shop": [], "user": []})
    with ThreadPoolExecutor(16) as ex:
        for res in ex.map(read_ann, files, chunksize=256):
            for key, source, stem, box in res:
                if source in ("shop", "user"):
                    groups[key][source].append((stem, box))

    keys = [k for k, g in groups.items() if g["shop"] and g["user"]]
    print("вещей с парой shop+user:", len(keys))
    random.Random(args.seed).shuffle(keys)
    keys = keys[: args.max_items]

    jobs = []
    for key in keys:
        for source in ("shop", "user"):
            for i, (stem, box) in enumerate(groups[key][source][:MAX_PER_SRC]):
                jobs.append((img_dir, key, source, stem, box, i))
    print("вырезок:", len(jobs))

    with ThreadPoolExecutor(8) as ex:
        ok = sum(ex.map(crop_one, jobs, chunksize=64))
    print(f"Готово: вещей={len(keys)}, сохранено={ok}, ошибок={len(jobs) - ok}")


if __name__ == "__main__":
    main()
