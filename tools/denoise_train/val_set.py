"""The frozen validation set: the exact damaged and clean clips, made once and then only
read, so that validation numbers of different runs, days and recipe versions compare.

    python val_set.py [--data D:/denoise_data] [--name v1]     make it (or check it)

Before, every start of train.py made the set again from fixed seeds: the same only while
the recipes, encoders and folders stayed the same. They did not (the hybrid's input PSNR
went from 30.83 to 30.34 dB when its run was resumed under newer recipes).

<data>/val_sets/<name>_f<frames>_c<crop>_n<clips>_s<seed>.pt   the clips
<same>.json                                                   its SHA-256, clip ids, encoders
<data>/val_sets/noisebase_split.json                          the held-out sequences (dataset.py)

A change of the recipes makes a new set only under a new name (--val-set v2)."""
import hashlib, json, os, sys, time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def freeze_noisebase_split(data):
    """Write down which Noisebase sequences are held out, once."""
    p = os.path.join(data, "val_sets", "noisebase_split.json")
    if os.path.exists(p):
        return
    from dataset import DataConfig, Noisebase

    n = Noisebase(DataConfig(data=data), "val")
    name = lambda ds: [os.path.basename(d) for d in ds]
    if n.seqs:
        _write_json(p, {"val": name(n.seqs), "spare": name(n.spare)})


def path_of(cfg, name):
    return os.path.join(cfg.data, "val_sets", f"{name}_f{cfg.frames}_c{cfg.crop}_n{cfg.val_size}_s{cfg.seed}.pt")


def frozen_val_set(cfg, name, degrader, device, workers=6):
    """(batches, id): the set read from disk, made first if it does not exist. The id is
    its name and the start of its SHA-256."""
    import torch

    os.makedirs(os.path.join(cfg.data, "val_sets"), exist_ok=True)
    freeze_noisebase_split(cfg.data)
    p = path_of(cfg, name)
    info = p[:-3] + ".json"
    if os.path.exists(p) != os.path.exists(info):
        raise RuntimeError(f"validation set incomplete: {p} and its .json must both be there")
    if not os.path.exists(p):
        from loader import val_batches
        from gpu_degrade import prepare_val

        c0, f0 = degrader.codecs.copy(), degrader.fallbacks.copy()
        vb = prepare_val(degrader, val_batches(cfg, cfg.val_size, 16, workers), device, seed=cfg.seed + 12345)
        used, falls = dict(degrader.codecs - c0), dict(degrader.fallbacks - f0)
        # The set's own encodes are not training's.
        degrader.codecs, degrader.fallbacks = c0, f0
        if falls:
            raise RuntimeError(f"validation set not saved, an encoder fell back: {falls}")
        torch.save(vb, p + ".tmp")
        sha = _sha(p + ".tmp")
        os.replace(p + ".tmp", p)
        ids = [[k, o] for b in vb for k, o in zip(b["kind"], b["origin"])]
        _write_json(info, {"sha256": sha, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "codecs": used, "clips": ids})
        print(f"validation set made: {p}", flush=True)
    want, got = json.load(open(info))["sha256"], _sha(p)
    if want != got:
        raise RuntimeError(f"validation set changed on disk: {p} ({got[:12]}, recorded {want[:12]})")
    vb = torch.load(p, map_location="cpu", weights_only=False)
    vid = f"{os.path.basename(p)[:-3]}:{got[:12]}"
    print(f"validation set {vid}", flush=True)
    return vb, vid


def same_as_before(run_dir, vid, resume=False, force=False):
    """Records the run's set; a resumed run must go on with the one it had."""
    p = os.path.join(run_dir, "val_set.json")
    old = json.load(open(p))["id"] if resume and os.path.exists(p) else None
    if old and old != vid:
        if not force:
            sys.exit(f"this run was validated on {old}, not {vid}: its numbers would not compare; use --force to accept")
        print(f"WARNING: validation set changed from {old} to {vid}; numbers before and after do not compare", flush=True)
    elif resume and not old and os.path.exists(os.path.join(run_dir, "val.jsonl")):
        print("WARNING: this run was validated before the set was frozen; numbers before and after may not compare", flush=True)
    _write_json(p, {"id": vid})
    return vid


def main():
    import argparse

    from dataset import DataConfig
    from gpu_degrade import GpuDegrader

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/denoise_data")
    ap.add_argument("--name", default="v1")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = DataConfig(data=a.data, frames=a.frames, crop=a.crop, seed=a.seed, val_size=a.size)
    degr = GpuDegrader(a.device, compress_workers=a.workers, seed=a.seed)
    try:
        frozen_val_set(cfg, a.name, degr, a.device, a.workers)
    finally:
        degr.close()


if __name__ == "__main__":
    main()
