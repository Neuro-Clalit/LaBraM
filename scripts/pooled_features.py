#!/usr/bin/env python
"""Pooled recording features of trained bag runs, for read-outs fitted after training.

A bag run predicts a recording's age from one vector per recording: the attention pool's
output over the window vectors (class token, with the projected handcrafted features of
``mil.window_features`` joined), which the head reads. This script writes that vector for
every recording of a run's validation fold and of the test split, i.e. for recordings the
run did not train on, so a read-out fitted on them is not fitted on memorised features.

For each ``--run NAME=FOLDER`` (a CV fold folder) and split it writes
``<out>/<NAME>_<split>.npz``: ``recordings`` [N], ``z`` [N, D] float32 (the head's input),
``pred`` [N] (the run's own age prediction, years; first head output) and ``age`` [N]
(years). The prediction is checked against the run's saved bag-weight file of the split
when there is one (``analysis/<split>_bag_weights_epoch<best>.parquet``).

    python scripts/pooled_features.py --out /data/runs/heedb/healthy_scale/features \\
        --data-path /data/runs/heedb/mil_features/cohort_view_compact \\
        --cv-split /data/runs/heedb/mil_phased_cv/P4_L1/fold_0/cv/cv_split.json \\
        --run P4F_f0=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1 \\
        --run P4F_f1=/data/runs/heedb/feature_candidates/runs/P4F_LN_L1_f1
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import status_counterfactual as sc  # noqa: E402


@torch.no_grad()
def extract(model, dataset, ch_names, device, mil_cfg, target_stats, batch_size=12, channel_drop=None,
            num_workers=8) -> dict:
    """``{recordings, z, pred, age}`` of ``dataset``, one row per recording. The encoder and the
    pool run under autocast; the head runs again on the pooled feature in float32."""
    import labram.utils as utils
    from labram.data.bags import RecordingBagDataset, collate_bags
    from labram.train.channel_drop import ChannelDropper
    from labram.train.train_mil import prepare
    m = getattr(model, "module", model)
    bags = RecordingBagDataset(dataset, train=False, max_windows=mil_cfg.eval_max_windows)
    loader = torch.utils.data.DataLoader(bags, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, collate_fn=collate_bags)
    dropper = ChannelDropper.from_config(channel_drop, ch_names)
    pooled = {}
    hook = m.head.register_forward_pre_hook(lambda _m, args: pooled.__setitem__("z", args[0]))
    stems, zs, preds, ages = [], [], [], []
    model.eval()
    try:
        for i, batch in enumerate(loader):
            x4, ci, bag, y, names = prepare(batch, device, ch_names, dropper, m.mil, train=False)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                model(x4, ci, bag=bag)
            z = pooled["z"].float()
            out = m.head(z).float()
            stems += [str(s) for s in names]
            zs.append(z.cpu())
            preds.append(out.reshape(len(z), -1)[:, 0].cpu())
            ages.append(y.reshape(len(y), -1)[:, 0].float().cpu())
            if i % 200 == 0:
                print(f"  batch {i}/{len(loader)}", flush=True)
    finally:
        hook.remove()
    return {"recordings": np.array(stems), "z": torch.cat(zs).numpy().astype(np.float32),
            "pred": utils.denormalize(torch.cat(preds).numpy(), target_stats).astype(np.float64),
            "age": utils.denormalize(torch.cat(ages).numpy(), target_stats).astype(np.float64)}


def check_against_run(res: dict, run_dir: str, split: str):
    """(mean, largest) absolute difference (years) to the predictions the run saved for ``split``;
    None without a file. The saved ones were computed in half precision, so single recordings
    differ by up to about 0.1 y."""
    try:
        saved = sc.reference_predictions(run_dir, split)
    except FileNotFoundError:
        return None
    if set(saved.index) != set(res["recordings"]):
        raise ValueError(f"{run_dir}, {split}: the recordings differ from the run's saved predictions "
                         f"({len(saved)} saved, {len(res['recordings'])} here)")
    d = np.abs(saved.reindex(res["recordings"]).to_numpy() - res["pred"])
    return float(d.mean()), float(d.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--data-path", required=True, help="the cohort the runs were trained on")
    ap.add_argument("--cv-split", default=None, help="fold partition (default: <run>/cv_split.json)")
    ap.add_argument("--checkpoint", default="checkpoint-best.pth")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bag-batch-size", type=int, default=12)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-diff", type=float, nargs=2, default=(0.02, 0.5), metavar=("MEAN", "LARGEST"),
                    help="allowed mean and largest absolute difference (years) to the run's saved predictions")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for spec in args.run:
        name, run_dir = spec.split("=", 1)
        todo = [s for s in args.splits if not os.path.exists(os.path.join(args.out, f"{name}_{s}.npz"))]
        if not todo:
            print(f"{name}: done", flush=True)
            continue
        model, cfg, bundle = sc.load_run(run_dir, args.data_path, args.checkpoint, todo, True, "none",
                                         cv_split=args.cv_split, class_targets=False)
        model.to(device)
        for split in todo:
            print(f"{name} {split}: fold {cfg.cross_validation.fold}", flush=True)
            res = extract(model, getattr(bundle, split), bundle.ch_names, device, cfg.mil, bundle.target_stats,
                          args.bag_batch_size, getattr(cfg, "channel_drop", None), args.num_workers)
            diff = check_against_run(res, run_dir, split)
            mae = float(np.abs(res["pred"] - res["age"]).mean())
            print(f"{name} {split}: {len(res['pred'])} recordings, feature size {res['z'].shape[1]}, "
                  f"MAE {mae:.3f} y, difference to the saved predictions "
                  + ("n/a" if diff is None else f"mean {diff[0]:.4f} y, largest {diff[1]:.4f} y"), flush=True)
            tmp = os.path.join(args.out, f".{name}_{split}.tmp.npz")
            np.savez(tmp, **res)
            if diff is not None and (diff[0] > args.max_diff[0] or diff[1] > args.max_diff[1]):
                os.replace(tmp, os.path.join(args.out, f"{name}_{split}.rejected.npz"))
                raise ValueError(f"{name} {split}: predictions differ from the run's (mean {diff[0]:.3f} y, "
                                 f"largest {diff[1]:.3f} y)")
            os.replace(tmp, os.path.join(args.out, f"{name}_{split}.npz"))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
