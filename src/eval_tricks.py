import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config as C
from dataset import ClothesDataset, eval_transform
from model import ClothNet


@torch.no_grad()
def extract(model, root, device, flip, bs=128):
    ds = ClothesDataset(root, eval_transform())
    loader = DataLoader(ds, batch_size=bs, num_workers=C.NUM_WORKERS)
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device)
        e = F.normalize(model(x).float(), dim=1)
        if flip:
            e2 = F.normalize(model(torch.flip(x, dims=[3])).float(), dim=1)
            e = F.normalize(e + e2, dim=1)
        out.append(e.cpu())
    return torch.cat(out), [it for _, it in ds.samples]


def recall(q, q_items, g, g_items, ks=(1, 5, 10, 20)):
    sims = q @ g.T
    top = sims.topk(max(ks), dim=1).indices.tolist()
    hits = {k: 0 for k in ks}
    for qi, row in enumerate(top):
        found = [g_items[j] == q_items[qi] for j in row]
        for k in ks:
            hits[k] += any(found[:k])
    return {k: 100 * hits[k] / len(q_items) for k in ks}


def qe(q, g, k):
    sims = q @ g.T
    v, i = sims.topk(k, dim=1)
    w = v.clamp(min=0) ** 3
    return F.normalize(q + (w.unsqueeze(2) * g[i]).sum(1), dim=1)


def dba(g, k):
    sims = g @ g.T
    v, i = sims.topk(k + 1, dim=1)
    w = v.clamp(min=0) ** 3
    return F.normalize((w.unsqueeze(2) * g[i]).sum(1), dim=1)


def show(name, r):
    print(f"{name:<28}" + "  ".join(f"R@{k}={v:5.1f}" for k, v in r.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.MODEL_PATH))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    model = ClothNet(ck["emb_dim"], ck["width"]).to(device)
    model.load_state_dict(ck["model"])

    for flip in (False, True):
        q, qi = extract(model, C.QUERY_DIR, device, flip)
        g, gi = extract(model, C.GALLERY_DIR, device, flip)
        tag = "flip" if flip else "base"
        show(tag, recall(q, qi, g, gi))
        for k in (1, 2, 3, 5):
            show(f"{tag} + QE k={k}", recall(qe(q, g, k), qi, g, gi))
        for k in (2, 3):
            g2 = dba(g, k)
            show(f"{tag} + DBA k={k}", recall(q, qi, g2, gi))
            show(f"{tag} + DBA k={k} + QE k=2", recall(qe(q, g2, 2), qi, g2, gi))


if __name__ == "__main__":
    main()
