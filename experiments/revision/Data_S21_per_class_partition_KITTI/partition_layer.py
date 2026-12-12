"""V7f with the score partition estimated per detector class (partition-only change).

Per class: window of past post-duplicate logits, nested-Otsu bands (t1, t2), rho, its running
median and the clean/noisy/cold mode, and from them each candidate's gates, discard threshold,
score handling and rescue band. Unchanged from V7f: duplicate handling and the motion-conditioned
match tolerance (both keyed to the pooled-stream mode), the pooled ECDF reference, the host
contract and all parameters. acmot_v7.py is imported, not modified.

The decision carries one association and one birth gate per passed candidate (arrays aligned with
`keep`); with a single class they equal V7f's scalar gates.
"""
from collections import deque

import numpy as np

from acmot_v7 import V7Decision, V7Layer, iou_matrix, logit, sigmoid


class PartitionPerClass(V7Layer):
    def reset(self):
        super().reset()
        self.cwin = {}
        self.crho = {}

    def _rho_deque(self):
        s = self.spec
        return deque(maxlen=max(1, int(s.rho_frames)) if int(s.rho_frames) > 0 else None)

    def _class_bands(self, c):
        pooled = self.window
        self.window = self.cwin[c]
        try:
            b = self._bands()
            nb = bool(getattr(self, "_no_bg", False))
        finally:
            self.window = pooled
        return b, nb

    def _operating_point(self, bands, rho_hist, A, B):
        """V7f's rules for (regime, ta, tb, tdisc) from one set of bands."""
        s = self.spec
        if bands is None:
            if s.cold == "none":
                return "cold", np.inf, np.inf, np.inf
            return "cold", A, B, -np.inf
        t1, t2, rho = bands
        rho_hist.append(rho)
        rho_bar = float(np.median(rho_hist))
        clean = s.regime == "clean" or (s.regime == "rho" and rho_bar >= 0.5)
        if clean:
            if s.clean == "native":
                ta, tb = A, B
            elif s.clean == "upper":
                ta, tb = float(min(A, t2)), float(min(B, t2))
            else:
                ta, tb = float(np.clip(A, t1, t2)), float(np.clip(B, t1, t2))
            return "clean", ta, tb, -np.inf
        if s.noisy_primary == "proj":
            ta, tb = float(np.clip(A, t1, t2)), float(np.clip(B, t1, t2))
        else:
            ta = t2 if s.noisy_primary == "t2" else t1
            tb = ta
        return "noisy", ta, tb, (t1 if s.noisy_ext == "otsu" else -np.inf)

    def step(self, boxes, scores, motion=None, classes=None) -> V7Decision:
        s, h = self.spec, self.host
        assert s.dup_scope != "primary" and s.rescue_band == "fg" and s.pool == "post"
        self.frame += 1
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        scores = np.asarray(scores, np.float64).reshape(-1)
        n = len(scores)
        cls = np.zeros(n, int) if classes is None else np.asarray(classes).reshape(-1).astype(int)
        A, B = logit(h.assoc), logit(h.birth)
        log = {}

        # pooled-stream mode, exactly as V7f (used for duplicates and motion only)
        regime, _, _, _ = self._operating_point(self._bands(), self.rho_hist, A, B)

        # per-class partition
        for c in np.unique(cls):
            if int(c) not in self.cwin:
                self.cwin[int(c)] = deque(maxlen=int(s.window))
                self.crho[int(c)] = self._rho_deque()
        op = {}
        for c in self.cwin:
            b, nb = self._class_bands(c)
            reg, ta, tb, td = self._operating_point(b, self.crho[c], A, B)
            op[c] = dict(bands=b, no_bg=nb, regime=reg, ta=ta, tb=tb, td=td)
        log["class_regime"] = {str(c): v["regime"] for c, v in op.items()}

        # duplicates: V7f rules selected by the pooled mode
        if s.dup_regime == "noisy" and regime == "cold" and s.cold_dup == "noisy":
            keep = self._duplicates(boxes, scores, cls)
        elif s.dup_regime == "noisy" and regime != "noisy":
            keep = self._duplicates(boxes, scores, cls, rule=s.dup_clean)
        else:
            keep = self._duplicates(boxes, scores, cls)
        L_in = logit(scores)
        L_all = L_in[keep]
        log["regime"] = regime

        ta_i = np.array([op[int(c)]["ta"] for c in cls], float)
        tb_i = np.array([op[int(c)]["tb"] for c in cls], float)
        td_i = np.array([op[int(c)]["td"] for c in cls], float)
        noisy_i = np.array([op[int(c)]["regime"] == "noisy" for c in cls], bool)

        passed = keep[L_all >= td_i[keep]] if len(keep) else keep
        Lp = logit(scores[passed])
        out = scores[passed].copy()
        assoc = sigmoid(ta_i[passed]).astype(float)
        birth = sigmoid(tb_i[passed]).astype(float)
        remap = np.ones(len(passed), bool) if s.scores == "ecdf" else (
            noisy_i[passed] if s.scores == "auto" else np.zeros(len(passed), bool))
        if remap.any():
            u = self._ecdf(scores[passed])
            r = np.where(Lp >= ta_i[passed], 0.5 + 0.5 * u, 0.1 + 0.4 * u)
            out[remap] = r[remap]
            assoc[remap] = 0.5
            bb = np.full(len(passed), 0.5)
            hi = remap & (tb_i[passed] > ta_i[passed])
            for k in np.where(hi)[0]:     # one value at a time, as V7f does
                bb[k] = float(0.5 + 0.5 * self._ecdf(np.array([sigmoid(tb_i[passed][k])]))[0])
            birth[remap] = bb[remap]

        n_rescued = 0
        if s.rescue == "track" and len(self.prev_tracks) and len(passed):
            single = h.low >= min(h.assoc, h.birth)
            floor_pass = np.minimum(assoc, birth) if single else np.full(len(passed), h.low)
            lo_fg = np.empty(len(passed))
            for k, j in enumerate(passed):
                o_c = op[int(cls[j])]
                if o_c["bands"] is None:
                    lo_fg[k] = np.inf
                elif single and s.bg_check and o_c["no_bg"]:
                    lo_fg[k] = 0.0
                else:
                    lo_fg[k] = sigmoid(o_c["bands"][0])
            o = np.asarray(out, np.float64)
            usable = passed[o > floor_pass]
            low_mask = (scores[passed] >= lo_fg) & (o <= floor_pass)
            low_c = passed[low_mask]
            if len(low_c):
                cov = iou_matrix(boxes[usable], self.prev_tracks).max(0) >= s.dup_iou if len(usable) \
                    else np.zeros(len(self.prev_tracks), bool)
                P = iou_matrix(boxes[low_c], self.prev_tracks)
                take = {}
                for j in np.where(~cov)[0]:
                    c = np.where(P[:, j] >= s.dup_iou)[0]
                    if len(c):
                        take[int(low_c[c[np.argmax(scores[low_c[c]])]])] = True
                if take:
                    idx = np.array(sorted(take), int)
                    pos = np.searchsorted(passed, idx)
                    out = np.array(out, np.float64)
                    out[pos] = floor_pass[pos] + 1e-3
                    n_rescued = len(idx)
        log.update(n_in=int(n), n_dup=int(n - len(keep)), n_pass=int(len(passed)),
                   n_primary=int((Lp >= ta_i[passed]).sum()), n_rescued=n_rescued)

        match = h.match
        if s.motion:
            r = self.motion_hist.ratio(motion)
            if s.motion_regime == "always" or regime == "noisy":
                match = min(0.95, 1.0 - (1.0 - h.match) / max(1.0, r))
            self.motion_hist.push(motion)
            log["motion_ratio"] = r
        log["match"] = match

        self.window.append(L_all)
        kc = cls[keep]
        for c in self.cwin:
            self.cwin[c].append(L_all[kc == c])
        if s.dup == "ctx" or s.dup_clean == "ctx":
            self.pair_hist.append(getattr(self, "_pair_ev", (0, 0)))
            self._pair_ev = (0, 0)
        if s.scores in ("ecdf", "auto") and (self.frame == 1 or self.frame % 10 == 0):
            self.ecdf_samples.append(scores[keep].copy())
            self.ecdf_sorted = np.sort(np.concatenate(self.ecdf_samples))
        return V7Decision(passed, out, assoc, birth, match, log)
