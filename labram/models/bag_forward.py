# --------------------------------------------------------
# Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI
# Recording-level (MIL) forward shared by every fine-tune model.
# ---------------------------------------------------------
"""``forward_bag`` for any model that has ``forward_features``, ``mil`` and ``head``.

The LaBraM :class:`~labram.models.neural_transformer.NeuralTransformer` and the
foreign-encoder :class:`~labram.models.fm_regressor.FoundationRegressor` both
use it, so bag training, the frozen-encoder phase and bag mixup behave the same
whatever encoder produces the window features.
"""
import contextlib

import torch

from labram.layers.mlp_head import CascadeMultiTaskHead


class BagForwardMixin:
    # Windows encoded per pass when no gradient is needed (evaluation, frozen
    # encoder): a whole long recording is one bag at evaluation, and encoding
    # its thousands of windows at once needs tens of GB. Windows are encoded
    # independently, so chunking does not change the result.
    BAG_ENCODE_CHUNK = 256

    def _encode_windows(self, x, channel_indices):
        n = self.BAG_ENCODE_CHUNK
        if torch.is_grad_enabled() or x.shape[0] <= n:
            return self.forward_features(x, channel_indices=channel_indices)
        return torch.cat([self.forward_features(x[i:i + n], channel_indices=channel_indices)
                          for i in range(0, x.shape[0], n)])

    def join_window_features(self, h, x, channel_indices, frozen=False, stems=None):
        """``h`` joined with the projected handcrafted features of the windows ``x``
        (``mil.window_features``; ``self.window_feat`` set by
        :func:`labram.train.train_mil.attach_mil`), or ``h`` itself without that
        branch. ``x`` must be the model's raw input (µV / 100, before any
        model-owned clip, re-reference or normalisation), so every encoder gets
        the same features. ``frozen``: no gradient for the trained projection
        (the attention-only epoch); ``stems``: the recording of every window
        (``mil.recording_features``)."""
        branch = getattr(self, 'window_feat', None)
        if branch is None:
            return h
        f = branch(x, channel_indices, frozen=frozen, stems=stems)
        return torch.cat((h, f.to(h.dtype)), dim=-1)

    def forward_bag(self, x, channel_indices, bag):
        """Recording-level MIL forward (``mil.*``; needs ``self.mil``, a
        :class:`labram.layers.bag_pool.MILPooling`).

        ``x`` ``[N, C, A, T]`` holds the real windows of ``B`` bags, flattened in
        bag order (``bag['mask'][b, k]`` marks them). ``bag`` keys: ``mask``
        ``[B, K]``; ``q`` ``[B, K, Q]`` raw descriptors or None; ``t`` ``[B, K]``
        window minutes; ``present`` ``[N, C]`` + ``ci_all`` to encode each
        window on its present channels (the channel-drop path); ``no_grad_encoder``
        (frozen encoder); ``mix`` ``(perm, lam)`` mixes the pooled embeddings of
        bags (mixup); ``stems`` the recording of each bag; ``condition`` ``[B, C]``
        the known status labels for a cascade head (:meth:`apply_head`). Returns ``(head output
        [B, ...], alpha [B, K], h [N, D])``; with ``mil.window_features`` ``h`` is
        the encoder's window feature joined with the projected handcrafted
        features of the window (what the attention, the pool and the head read).
        """
        mask = bag['mask']
        ctx = torch.no_grad() if bag.get('no_grad_encoder') else contextlib.nullcontext()
        with ctx:
            present = bag.get('present')
            if present is None:
                h = self._encode_windows(x, channel_indices)
            else:
                ci_all = bag['ci_all']
                patterns, inverse = torch.unique(present, dim=0, return_inverse=True)
                parts, rows = [], []
                for p in range(patterns.shape[0]):
                    idx = (inverse == p).nonzero().squeeze(1)
                    chans = patterns[p].nonzero().squeeze(1)
                    if chans.numel() == 0:
                        raise ValueError("a window has no channel with signal")
                    ci = [ci_all[0]] + [ci_all[int(c) + 1] for c in chans]
                    parts.append(self._encode_windows(x[idx][:, chans], ci))
                    rows.append(idx)
                order = torch.argsort(torch.cat(rows))
                h = torch.cat([f.to(parts[0].dtype) for f in parts])[order]
        if getattr(self, 'window_feat', None) is not None:
            stems = bag.get('stems')
            if stems is not None:            # the recording of every window, for mil.recording_features
                stems = [stems[i] for i in mask.nonzero(as_tuple=True)[0].tolist()]
            # from the full input: absent channels are zeros there, whatever subset was encoded
            h = self.join_window_features(h, x, channel_indices, frozen=bool(bag.get('no_grad_encoder')),
                                          stems=stems)
        b, k = mask.shape
        hb = h.new_zeros(b, k, h.shape[-1])
        hb = hb.index_put((mask.nonzero(as_tuple=True)), h)
        z, alpha, _ = self.mil(hb, mask, bag.get('q'), bag.get('t'))
        mix = bag.get('mix')
        if mix is not None:
            perm, lam = mix
            z = lam * z + (1 - lam) * z[perm]
        return self.apply_head(z.to(self.head_dtype()), bag.get('condition')), alpha, h

    def apply_head(self, z, condition=None):
        """The head on the feature ``z``. A cascade head (``multitask_head.cascade``)
        also takes ``condition``, the known status labels of the samples (the
        target's class columns, NaN = unknown), for teacher forcing and
        ``intervene('label')``; every other head ignores it."""
        if condition is not None and isinstance(self.head, CascadeMultiTaskHead):
            return self.head(z, status=condition)
        return self.head(z)

    def head_dtype(self):
        return next(self.head.parameters()).dtype
