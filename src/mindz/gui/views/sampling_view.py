"""Next-word sampling: the text written so far, the candidate words through
logits → ÷T → softmax → top-k, and the dice on the cumulative bar."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from ...core.i18n import ui
from .base import Canvas, F, MF, ease

STAGES = [("sp_logits", "z", "logits"), ("sp_temp", "z / T", "temperature"), ("sp_softmax", "p", "softmax"),
          ("sp_topk", "top-k", "top_k"), ("sp_topp", "top-p", "top_p"), ("sp_sample", "u ~ U(0,1)", "sampling"),
          ("sp_greedy", "argmax", "greedy")]
PICK = ("sp_topk", "sp_topp", "sp_sample", "sp_greedy", "sp_append")


class SamplingView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        ex = fr.extra
        text = ex.get("text", [])
        labels = ex.get("labels")
        pick = ex.get("pick", -1)

        # ---------------- text
        tr = QRectF(20, 16, 1160, 134)
        self.panel(p, tr, ui(L, "text_so_far"), "text", "autoregressive")
        fm = QFontMetricsF(MF(18, QFont.Weight.DemiBold))
        x, y = tr.x() + 20, tr.y() + 52
        for k, w in enumerate(text):
            tw = fm.horizontalAdvance(w) + 22
            if x + tw > tr.right() - 20:
                x = tr.x() + 20
                y += 42
            last = k == len(text) - 1
            fresh = last and ph == "sp_append"
            fill = QColor(pal.accent) if fresh else (QColor(pal.raised) if last else QColor(pal.surface2))
            a = ease(self.progress) if fresh else 1.0
            r = QRectF(x, y + (1 - a) * 14, tw, 36)
            self.chip(p, r, w, fill, self.ink_on(fill) if fresh else pal.text,
                      border=pal.accent if (last and not fresh and ph != "sp_done") else None, size=18,
                      weight=QFont.Weight.DemiBold, radius=9)
            x += tw + 8
        if ph not in ("sp_done",):
            p.setPen(QPen(pal.accent, 2.4))
            p.drawLine(QPointF(x + 2, y + 6), QPointF(x + 2, y + 30))

        # ---------------- stage strip
        br = QRectF(20, 166, 760, 498)
        self.panel(p, br, "")
        sx = br.x() + 16
        present = {f.phase for f in self.trace.frames}
        stages = [s for s in STAGES if s[0] in present]
        sw = (br.width() - 32 - 8 * (len(stages) - 1)) / len(stages)
        cur_stage = {"sp_append": "sp_greedy" if meta.get("greedy") else "sp_sample", "sp_start": None,
                     "sp_done": None}.get(ph, ph)
        for k, (key, label, concept) in enumerate(stages):
            r = QRectF(sx + k * (sw + 8), br.y() + 14, sw, 30)
            on = key == cur_stage
            self.chip(p, r, label, pal.accent if on else pal.surface2, pal.accent_text if on else pal.muted,
                      border=None if on else pal.line, size=12, weight=QFont.Weight.DemiBold)
            self.hit(r, "stage:" + key, concept)
            if k < len(stages) - 1:
                p.setPen(pal.faint)
                p.setFont(F(12))
                p.drawText(QRectF(r.right(), r.y(), 8, r.height()), Qt.AlignmentFlag.AlignCenter, "›")
        if labels is None:
            p.setPen(pal.faint)
            p.setFont(F(15))
            msg = " ".join(text) if ph == "sp_done" else ""
            p.drawText(br.adjusted(30, 60, -30, -30), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, msg)
        else:
            prev = ex.get("prev", "")
            p.setPen(pal.muted)
            p.setFont(MF(13))
            p.drawText(QRectF(br.x() + 18, br.y() + 54, br.width() - 36, 20), Qt.AlignmentFlag.AlignLeft,
                       f"P( · | \"{prev}\" )")
            logits, scaled = self.val("logits"), self.val("scaled")
            probs, kept = self.val("probs"), self.val("kept")
            mode = "logit" if ph in ("sp_logits", "sp_temp") else "prob"
            vals = (scaled if (ph == "sp_temp" and scaled is not None) else logits) if mode == "logit" else \
                (kept if (ph in PICK and kept is not None and np.isfinite(kept).all()) else probs)
            rows = len(labels)
            rh = (br.height() - 120) / (rows + 1)
            lx = br.x() + 130
            lw = br.width() - 220
            zero = lx + lw * (0.62 if mode == "logit" else 0.0)
            vmax = max(1e-9, float(np.nanmax(np.abs(vals)))) if mode == "logit" else 1.0
            for k in range(rows):
                yy = br.y() + 86 + k * rh
                w = labels[k]
                chosen = k == pick and ph in ("sp_sample", "sp_greedy", "sp_append")
                p.setPen(pal.text if chosen else pal.muted)
                p.setFont(MF(14, QFont.Weight.DemiBold if chosen else QFont.Weight.Normal))
                p.drawText(QRectF(br.x() + 10, yy, 112, rh - 4), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, w)
                track = QRectF(lx, yy + rh * 0.2, lw, rh * 0.6)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.surface2)
                p.drawRoundedRect(track, 5, 5)
                v = float(vals[k]) if vals is not None else float("nan")
                if v == v:
                    if mode == "logit":
                        ln = lw * (0.38 if v >= 0 else 0.62) * abs(v) / vmax
                        bar = QRectF(zero, track.y(), ln, track.height()) if v >= 0 else QRectF(zero - ln, track.y(), ln, track.height())
                        col = QColor(pal.pos if v >= 0 else pal.neg)
                        if v < 0:
                            col.setAlphaF(0.45)
                        txt = f"{v:+.2f}"
                    else:
                        removed = ph in PICK and kept is not None and v == 0 and probs[k] > 0
                        if removed:
                            pv = float(probs[k])
                            bar = QRectF(lx, track.y(), lw * pv, track.height())
                            p.setPen(QPen(pal.faint, 1, Qt.PenStyle.DashLine))
                            p.setBrush(Qt.BrushStyle.NoBrush)
                            p.drawRoundedRect(bar, 5, 5)
                            p.setPen(pal.faint)
                            p.setFont(MF(12))
                            p.drawText(QRectF(lx + lw + 6, yy, 80, rh - 4), Qt.AlignmentFlag.AlignVCenter, "✕")
                            continue
                        bar = QRectF(lx, track.y(), lw * v, track.height())
                        col = pal.accent if (chosen or (k == 0 and ph == "sp_softmax")) else pal.line2
                        txt = f"{v * 100:.1f}%"
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(col)
                    p.drawRoundedRect(bar, 5, 5)
                    p.setPen(pal.text if chosen else pal.muted)
                    p.setFont(MF(12, QFont.Weight.DemiBold))
                    p.drawText(QRectF(lx + lw + 6, yy, 80, rh - 4), Qt.AlignmentFlag.AlignVCenter, txt)
                self.hit(QRectF(br.x() + 10, yy, br.width() - 20, rh - 2), "bar",
                         "logits" if mode == "logit" else ("sampling" if chosen else "softmax"))
            if mode == "logit":
                p.setPen(QPen(pal.line2, 1.4))
                p.drawLine(QPointF(zero, br.y() + 80), QPointF(zero, br.y() + 86 + rows * rh))
            else:
                rest = self.val("rest")
                if rest is not None:
                    yy = br.y() + 86 + rows * rh
                    p.setPen(pal.faint)
                    p.setFont(MF(13))
                    p.drawText(QRectF(br.x() + 10, yy, 112, rh - 4), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                               ui(L, "others"))
                    p.drawText(QRectF(lx, yy, lw, rh - 4), Qt.AlignmentFlag.AlignVCenter, f"{float(rest) * 100:.2f}%")

        # ---------------- dice
        dr = QRectF(796, 166, 384, 498)
        self.panel(p, dr, ui(L, "cum"), "dice", "sampling")
        chips = [("T", f"{meta['T']:g}", "temperature"), ("k", str(meta["k"]) if meta["k"] else "—", "top_k"),
                 ("p", f"{meta.get('p', 0):g}" if meta.get("p") else "—", "top_p")]
        if meta.get("greedy"):
            chips = [("T", f"{meta['T']:g}", "temperature"), ("argmax", "✓", "greedy")]
        cw = (dr.width() - 32 - 8 * (len(chips) - 1)) / len(chips)
        for k, (name, val, concept) in enumerate(chips):
            r = QRectF(dr.x() + 16 + k * (cw + 8), dr.y() + 40, cw, 54)
            p.setPen(QPen(pal.line, 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(r, 10, 10)
            p.setPen(pal.muted)
            p.setFont(MF(11))
            p.drawText(QRectF(r.x() + 12, r.y(), 60, r.height()), Qt.AlignmentFlag.AlignVCenter, name)
            p.setPen(pal.accent)
            p.setFont(MF(20, QFont.Weight.DemiBold))
            p.drawText(QRectF(r.x(), r.y(), r.width() - 14, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, val)
            self.hit(r, "chip:" + name, concept)
        probs, kept = self.val("probs"), self.val("kept")
        q = kept if (kept is not None and np.isfinite(kept).all()) else probs
        bar = QRectF(dr.x() + 60, dr.y() + 112, 64, dr.height() - 140)
        p.setPen(QPen(pal.line, 1))
        p.setBrush(pal.surface2)
        p.drawRoundedRect(bar, 8, 8)
        if labels is not None and q is not None and np.isfinite(q).all():
            acc = 0.0
            for k, v in enumerate(list(q) + [max(0.0, 1 - float(np.sum(q)))]):
                v = float(v)
                if v <= 0:
                    continue
                y0 = bar.y() + bar.height() * acc
                h = bar.height() * v
                is_rest = k == len(q)
                col = QColor(pal.faint if is_rest else pal.cat(k))
                if not is_rest and k == pick and ph in ("sp_sample", "sp_greedy", "sp_append"):
                    col = QColor(pal.accent)
                p.setPen(QPen(pal.bg, 1))
                p.setBrush(col)
                p.drawRect(QRectF(bar.x(), y0, bar.width(), h))
                if h > 15:
                    p.setPen(pal.muted if not (k == pick and ph in ("sp_sample", "sp_greedy", "sp_append")) else pal.text)
                    p.setFont(MF(11, QFont.Weight.DemiBold))
                    p.drawText(QRectF(bar.right() + 10, y0, 200, h), Qt.AlignmentFlag.AlignVCenter,
                               (ui(L, "others") if is_rest else labels[k]) + f"  {acc:.2f}–{acc + v:.2f}")
                acc += v
            u = self.val("u")
            if u is not None and ph == "sp_sample":
                uy = bar.y() + bar.height() * float(u) * ease(self.progress)
                p.setPen(QPen(pal.text, 2.6))
                p.drawLine(QPointF(bar.x() - 30, uy), QPointF(bar.right() + 4, uy))
                path = QPainterPath(QPointF(bar.x() - 30, uy - 7))
                path.lineTo(QPointF(bar.x() - 18, uy))
                path.lineTo(QPointF(bar.x() - 30, uy + 7))
                path.closeSubpath()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.text)
                p.drawPath(path)
                p.setPen(pal.text)
                p.setFont(MF(12, QFont.Weight.DemiBold))
                p.drawText(QRectF(bar.x() - 58, uy - 24, 60, 16), Qt.AlignmentFlag.AlignLeft, f"u={float(u):.2f}")
        p.setPen(pal.faint)
        p.setFont(MF(10))
        p.drawText(QRectF(bar.x() - 10, bar.y() - 16, 40, 14), Qt.AlignmentFlag.AlignLeft, "0")
        p.drawText(QRectF(bar.x() - 10, bar.bottom() + 2, 40, 14), Qt.AlignmentFlag.AlignLeft, "1")
        self.hit(bar, "bar_cum", "sampling")
