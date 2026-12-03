"""BPE tokenization: every word as a row of token chips, the most frequent pairs,
and the vocabulary growing merge by merge."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen

from ...core.i18n import ui
from .base import Canvas, F, MF


class TokensView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L = self.pal, self.frame, self.lang
        ex = fr.extra
        ph = fr.phase
        words, count, split, vocab = ex["words"], ex["count"], ex["split"], ex["vocab"]
        best = ex.get("best")
        new = ex.get("ab")
        ids = ex.get("ids")

        # ---------------- words
        wr = QRectF(20, 16, 770, 648)
        self.panel(p, wr, ui(L, "words"))
        if ph == "tk_text":
            p.setPen(pal.text)
            p.setFont(F(22))
            p.drawText(wr.adjusted(40, 60, -40, -40), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop |
                       Qt.TextFlag.TextWordWrap, self.trace.meta["text"])
            self.hit(wr, "text", "corpus")
        else:
            shown = words[:15]
            rh = min(40.0, (wr.height() - 70) / max(1, len(shown)))
            fsize = min(15.0, rh * 0.42)
            fm = QFontMetricsF(MF(fsize, QFont.Weight.DemiBold))
            for r, w in enumerate(shown):
                y = wr.y() + 46 + r * rh
                p.setPen(pal.faint)
                p.setFont(MF(11))
                p.drawText(QRectF(wr.x() + 14, y, 40, rh - 6), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                           f"×{count[w]}")
                x = wr.x() + 66
                toks = split[w]
                k = 0
                while k < len(toks):
                    t = toks[k]
                    pair = best is not None and ph == "tk_count" and k + 1 < len(toks) and (toks[k], toks[k + 1]) == best
                    tw = fm.horizontalAdvance(t) + 16
                    if pair:
                        t2 = toks[k + 1]
                        tw2 = fm.horizontalAdvance(t2) + 16
                        box = QRectF(x - 3, y + 1, tw + tw2 + 7, rh - 8)
                        p.setPen(QPen(pal.accent, 1.8, Qt.PenStyle.DashLine))
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.drawRoundedRect(box, 8, 8)
                    is_new = ph in ("tk_merge",) and new is not None and t == new
                    fill = QColor(pal.accent) if is_new else QColor(pal.surface2)
                    if ph == "tk_done":
                        fill = QColor(pal.cat(vocab.index(t) % 8))
                        fill.setAlphaF(0.30)
                    rect = QRectF(x, y + 4, tw, rh - 14)
                    self.chip(p, rect, t, fill, self.ink_on(fill) if is_new else pal.text,
                              border=None if is_new else pal.line, size=fsize, weight=QFont.Weight.DemiBold)
                    if ph == "tk_done" and ids is not None:
                        p.setPen(pal.faint)
                        p.setFont(MF(9))
                        p.drawText(QRectF(x, rect.bottom() - 1, tw, 11), Qt.AlignmentFlag.AlignCenter, str(ids[t]))
                    self.hit(rect, "tok", "merge" if is_new else ("subword" if len(t) > 1 else "characters"))
                    x += tw + 5
                    k += 1
            if len(words) > len(shown):
                p.setPen(pal.faint)
                p.setFont(MF(11))
                p.drawText(QRectF(wr.x() + 66, wr.bottom() - 24, 300, 16), Qt.AlignmentFlag.AlignLeft,
                           f"+{len(words) - len(shown)} …")
            # totals
            if ph != "tk_text":
                ntok = sum(len(split[w]) * count[w] for w in words)
                nchar = sum((len(w) + 1) * count[w] for w in words)
                p.setPen(pal.muted)
                p.setFont(MF(12, QFont.Weight.DemiBold))
                p.drawText(QRectF(wr.x() + 16, wr.y() + 10, wr.width() - 32, 18), Qt.AlignmentFlag.AlignRight,
                           f"{nchar} {ui(L, 'chars_n')} → {ntok} {ui(L, 'tokens_n')}")

        # ---------------- pairs
        pr = QRectF(806, 16, 374, 300)
        self.panel(p, pr, ui(L, "pairs"), "pairs", "pair_count")
        pairs = ex.get("pairs")
        if pairs:
            top = max(c for _, c in pairs)
            rh = (pr.height() - 56) / 8
            for r, ((a, b), c) in enumerate(pairs[:8]):
                y = pr.y() + 42 + r * rh
                is_best = best is not None and (a, b) == best
                self.chip(p, QRectF(pr.x() + 14, y + 2, 120, rh - 6), f"{a} {b}",
                          pal.accent if is_best else pal.surface2, pal.accent_text if is_best else pal.text,
                          size=12, weight=QFont.Weight.DemiBold)
                track = QRectF(pr.x() + 144, y + rh / 2 - 6, pr.width() - 200, 10)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.surface2)
                p.drawRoundedRect(track, 4, 4)
                p.setBrush(pal.accent if is_best else pal.line2)
                p.drawRoundedRect(QRectF(track.x(), track.y(), track.width() * c / top, track.height()), 4, 4)
                p.setPen(pal.text if is_best else pal.muted)
                p.setFont(MF(12, QFont.Weight.DemiBold))
                p.drawText(QRectF(track.right() + 6, y, 40, rh - 4), Qt.AlignmentFlag.AlignVCenter, str(c))
        else:
            p.setPen(pal.faint)
            p.setFont(F(13))
            p.drawText(pr.adjusted(20, 40, -20, -20), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, "—")

        # ---------------- vocabulary
        vr = QRectF(806, 332, 374, 332)
        self.panel(p, vr, f"{ui(L, 'vocab')} · |V| = {len(vocab)}", "vocab", "vocabulary")
        x, y = vr.x() + 14, vr.y() + 40
        fm = QFontMetricsF(MF(12, QFont.Weight.DemiBold))
        for i, t in enumerate(vocab):
            tw = fm.horizontalAdvance(t) + 14 + (fm.horizontalAdvance(str(i)) + 4 if ph == "tk_done" else 0)
            if x + tw > vr.right() - 12:
                x = vr.x() + 14
                y += 30
            if y > vr.bottom() - 30:
                p.setPen(pal.faint)
                p.setFont(MF(11))
                p.drawText(QRectF(x, y - 30, 60, 24), Qt.AlignmentFlag.AlignVCenter, "…")
                break
            is_new = new is not None and t == new and ph == "tk_merge"
            merged = len(t) > 1 and t != "▁"
            fill = QColor(pal.accent) if is_new else (QColor(pal.raised) if merged else QColor(pal.surface2))
            label = f"{t}" if ph != "tk_done" else f"{i} {t}"
            self.chip(p, QRectF(x, y, tw, 24), label, fill, self.ink_on(fill) if is_new else (pal.text if merged else pal.muted),
                      border=pal.accent if merged and not is_new else None, size=12, weight=QFont.Weight.DemiBold)
            x += tw + 6
