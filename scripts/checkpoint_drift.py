"""Did the encoder of a fine-tune run train, and what does its head read?

Two read-only checks on saved checkpoints, written for the REVE run with handcrafted window features
that did not learn (``docs/window_features.md`` Section 8.4):

* **Encoder against its released weights** (``--released``, a ``.safetensors`` file of a foreign
  encoder; checkpoint keys are the released names behind ``--prefix``): over the weight matrices
  both hold, the median cosine between the trained and the released matrix and the median ratio of
  their norms. A frozen encoder gives cosine 1 and ratio 1.
* **Head weights per input block**: the linear head reads the joined window vector
  (``labram/models/bag_forward.py::join_window_features``): first the encoder's values, then the
  projected handcrafted features (the last ``window_feat`` output values, none in a run without
  features). The L2 norm of the head's weights on each block says which block the prediction is
  read from; ``--pair A:B`` adds the cosine between the head weights of two checkpoints per block
  (near 1 = the read-out direction has settled).

Usage::

    F=/data/runs/heedb/fm_encoders
    PYTHONPATH=$PWD .venv/bin/python scripts/checkpoint_drift.py \\
        --released /data/models/fm_weights/reve-base/model.safetensors \\
        --run "RV5F_LN_L1 epoch 4=$F/heedb_mil_RV5F_LN_L1_fold0_local_cv5/fold_0/checkpoint-4.pth" \\
        --run "RV5F_LN_L1 epoch 6=$F/heedb_mil_RV5F_LN_L1_fold0_local_cv5/fold_0/checkpoint.pth" \\
        --pair "RV5F_LN_L1 epoch 4:RV5F_LN_L1 epoch 6" --out docs/data/window_features/reve_features_checkpoints.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch


def model_state(path: str):
    """(model state dict, saved epoch) of a training checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["model"], ck.get("epoch")


def encoder_drift(state: dict, released: dict, prefix: str) -> dict:
    """Median cosine and norm ratio (trained / released) over the weight matrices of ``released``
    found in ``state`` under ``prefix``; empty if the checkpoint holds none of them."""
    cos, ratio = [], []
    for name, w0 in released.items():
        w = state.get(prefix + name)
        if w is None or w0.dim() < 2 or w.shape != w0.shape:
            continue
        a, b = w.double().flatten(), w0.double().flatten()
        cos.append(float(a @ b / (a.norm() * b.norm())))
        ratio.append(float(a.norm() / b.norm()))
    if not cos:
        return {}
    return {"encoder matrices": len(cos), "encoder cosine": float(np.median(cos)),
            "encoder norm ratio": float(np.median(ratio))}


def head_blocks(state: dict):
    """(weights on the encoder values, weights on the feature values) of the linear head."""
    w = state["head.weight"].double().flatten()
    n_feat = state["window_feat.out_norm.weight"].numel() if "window_feat.out_norm.weight" in state else (
        state["window_feat.proj.weight"].shape[0] if "window_feat.proj.weight" in state else 0)
    return w[: w.numel() - n_feat], w[w.numel() - n_feat:]


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a @ b / (a.norm() * b.norm())) if a.numel() and a.numel() == b.numel() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], metavar="NAME=CHECKPOINT", required=True)
    ap.add_argument("--released", help="released encoder weights (.safetensors)")
    ap.add_argument("--prefix", default="backbone.net.", help="checkpoint key prefix of the released names")
    ap.add_argument("--pair", action="append", default=[], metavar="A:B",
                    help="cosine between the head weights of two runs, per block (repeat)")
    ap.add_argument("--out", help="CSV of the per-checkpoint table")
    args = ap.parse_args()
    released = {}
    if args.released:
        from safetensors.torch import load_file
        released = load_file(args.released)
    rows, heads = [], {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        state, epoch = model_state(path)
        enc, feat = heads[name] = head_blocks(state)
        row = {"checkpoint": name, "epoch": epoch, **encoder_drift(state, released, args.prefix),
               "head inputs, encoder": enc.numel(), "head norm, encoder": float(enc.norm()),
               "head inputs, features": feat.numel(),
               "head norm, features": float(feat.norm()) if feat.numel() else float("nan")}
        rows.append(row)
        del state
    table = pd.DataFrame(rows)
    for spec in args.pair:
        a, b = spec.split(":", 1)
        table.loc[table["checkpoint"] == b, "head cosine to"] = a
        table.loc[table["checkpoint"] == b, "head cosine, encoder"] = cosine(heads[a][0], heads[b][0])
        table.loc[table["checkpoint"] == b, "head cosine, features"] = cosine(heads[a][1], heads[b][1])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table.round(3).to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
