import argparse
import shutil
from pathlib import Path

import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--link", action="store_true", help="hardlink вместо копирования")
    args = ap.parse_args()
    src = Path(args.src)

    part = next(iter(src.rglob("list_eval_partition.txt")), None)
    if part is None:
        raise SystemExit("Не найден list_eval_partition.txt")

    imgs = {}  # путь -> item_id
    skipped = {"val": 0, "test": 0}
    for line in part.read_text().splitlines()[2:]:
        p = line.split()
        if len(p) != 4:
            continue
        a, b, item, status = p
        if status != "train":
            if status in skipped:
                skipped[status] += 1
            continue
        imgs[a] = item
        imgs[b] = item

    done = missing = 0
    for rel, item in imgs.items():
        img = src / rel
        if not img.exists():
            missing += 1
            continue
        parts = Path(rel).parts
        dst = C.TRAIN_DIR / f"c2s_{item}" / f"{parts[2]}_{img.name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            if args.link:
                try:
                    dst.hardlink_to(img)
                except OSError:
                    shutil.copy2(img, dst)
            else:
                shutil.copy2(img, dst)
        done += 1
    print(f"Готово: файлов={done}, не найдено={missing}, "
          f"пропущено пар val={skipped['val']}, test={skipped['test']}")


if __name__ == "__main__":
    main()
