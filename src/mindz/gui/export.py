"""Export a lesson: PNG and SVG pictures, a GIF or MP4 animation, a PDF report;
save and open sessions (.mindz)."""
from __future__ import annotations

import datetime as _dt
import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QMarginsF, QRectF, QSize, Qt
from PySide6.QtGui import (QColor, QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument,
                           QTextOption)

from .. import __version__
from ..core import glossary, lessons, topics
from ..core.i18n import is_rtl, phase, ui

SESSION_FORMAT = 1


def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html or "")


class _Frame:
    """Temporarily show frame ``i`` of a view (for painting off screen) and restore it afterwards."""

    def __init__(self, view, i: int):
        self.view, self.i = view, i

    def __enter__(self):
        v = self.view
        self.saved = (v.index, v.frame, v.progress, v._xf, v.edit_kind)
        v.index, v.frame, v.progress = self.i, v.trace[self.i], 1.0
        v.edit_kind = None
        return v

    def __exit__(self, *exc):
        v = self.view
        v.index, v.frame, v.progress, v._xf, v.edit_kind = self.saved
        v.update()


def render_image(view, i: int, width: int, height: int | None = None) -> QImage:
    height = height or int(round(width * view.VH / view.VW))
    img = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(view.pal.bg)
    with _Frame(view, i):
        p = QPainter(img)
        view.paint_into(p, width, height, overlay=False)
        p.end()
    return img


def save_png(view, i: int, path: str, scale: int = 2) -> None:
    img = render_image(view, i, int(view.VW * scale))
    if not img.save(path, "PNG"):
        raise OSError(path)


def save_svg(view, i: int, path: str, title: str = "") -> None:
    from PySide6.QtSvg import QSvgGenerator
    gen = QSvgGenerator()
    gen.setFileName(path)
    gen.setSize(QSize(int(view.VW), int(view.VH)))
    gen.setViewBox(QRectF(0, 0, view.VW, view.VH))
    gen.setTitle(title or "mindz")
    gen.setDescription(f"mindz {__version__}")
    with _Frame(view, i):
        p = QPainter(gen)
        view.paint_into(p, view.VW, view.VH, grid=False, overlay=False)
        p.end()


def _frames_for_animation(trace, max_frames: int = 160) -> list[int]:
    n = len(trace)
    if n <= max_frames:
        return list(range(n))
    step = n / max_frames
    return sorted({int(k * step) for k in range(max_frames)} | {n - 1})


def save_gif(view, path: str, width: int = 960, fps: int = 4, progress=None) -> None:
    """Animated GIF of the whole run (every step, the last one held a little longer)."""
    from PIL import Image
    frames = []
    idx = _frames_for_animation(view.trace)
    for k, i in enumerate(idx):
        img = render_image(view, i, width)
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "PNG")
        frames.append(Image.open(io.BytesIO(bytes(buf.data()))).convert("RGB").quantize(colors=200, dither=0))
        if progress:
            progress(k + 1, len(idx))
    dur = [int(1000 / max(1, fps))] * len(frames)
    dur[-1] = 2500
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True, disposal=2)


def ffmpeg_path() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - optional helper
        return None


def save_mp4(view, path: str, width: int = 1280, fps: int = 4, progress=None) -> None:
    """MP4 (H.264) of the whole run; needs ffmpeg on the PATH (or the imageio-ffmpeg package)."""
    exe = ffmpeg_path()
    if not exe:
        raise FileNotFoundError("ffmpeg")
    width -= width % 2
    idx = _frames_for_animation(view.trace, 400)
    with tempfile.TemporaryDirectory() as tmp:
        k = 0
        for n, i in enumerate(idx):
            img = render_image(view, i, width)
            if img.height() % 2:
                img = img.copy(0, 0, img.width(), img.height() - 1)
            reps = 3 * fps if n == len(idx) - 1 else 1          # hold the last step for three seconds
            for _ in range(reps):
                img.save(str(Path(tmp) / f"f{k:05d}.png"), "PNG")
                k += 1
            if progress:
                progress(n + 1, len(idx))
        cmd = [exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(Path(tmp) / "f%05d.png"),
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        subprocess.run(cmd, check=True, capture_output=True)


# ------------------------------------------------------------------ PDF report
def report_frames(trace, topic: str, lang: str, every: bool = False) -> list[int]:
    """Which steps go into the report: the moments the lesson talks about, plus the first and last step."""
    if every:
        return list(range(len(trace)))
    steps, _ = lessons.lesson(topic, lang)
    out = []
    for st in steps:
        for i, fr in enumerate(trace.frames):
            if fr.phase == st["phase"]:
                out.append(i)
                break
    first_of = {}
    for i, fr in enumerate(trace.frames):
        first_of.setdefault(fr.phase, i)
    out += list(first_of.values())
    out.append(len(trace) - 1)
    return sorted(set(out))


def save_pdf(view, path: str, *, topic: str, lang: str, params: dict, custom: bool, level: str = "detail",
             every: bool = False, explain: bool = True, progress=None) -> int:
    """A report of the lesson: a cover with the settings, one page per step (vector diagram, what happens,
    the formula, the concept) and the lesson's question with its answer. Returns the page count."""
    trace = view.trace
    pdf = QPdfWriter(path)
    pdf.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    pdf.setPageOrientation(QPageLayout.Orientation.Landscape)
    pdf.setPageMargins(QMarginsF(12, 12, 12, 12), QPageLayout.Unit.Millimeter)
    pdf.setResolution(144)
    pdf.setTitle(f"mindz · {ui(lang, topic)}")
    pdf.setCreator(f"mindz {__version__}")
    pal = view.pal
    rtl = is_rtl(lang)
    p = QPainter(pdf)
    W = pdf.width()
    H = pdf.height()
    ink, muted, accent = QColor("#14181D"), QColor("#5B6670"), QColor(pal.accent)

    def text_block(html: str, rect: QRectF, size: float, color: QColor, bold=False) -> float:
        doc = QTextDocument()
        f = QFont(view.font())
        f.setPointSizeF(size)
        f.setBold(bold)
        doc.setDefaultFont(f)
        opt = QTextOption()
        opt.setTextDirection(Qt.LayoutDirection.RightToLeft if rtl else Qt.LayoutDirection.LeftToRight)
        opt.setWrapMode(QTextOption.WrapMode.WordWrap)
        doc.setDefaultTextOption(opt)
        doc.setDefaultStyleSheet(f"body {{ color: {color.name()}; }}")
        doc.setHtml(f"<body style='color:{color.name()}'>{html}</body>")
        doc.setTextWidth(rect.width())
        p.save()
        p.translate(rect.topLeft())
        doc.drawContents(p, QRectF(0, 0, rect.width(), rect.height()))
        p.restore()
        return doc.size().height()

    def footer(n: int) -> None:
        p.setPen(muted)
        f = QFont(view.font())
        f.setPointSizeF(7.5)
        p.setFont(f)
        p.drawText(QRectF(0, H - 26, W, 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f"mindz {__version__} · {ui(lang, topic)}")
        p.drawText(QRectF(0, H - 26, W, 24), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(n))

    # ---- cover
    chapter = next((ui(lang, "ch_" + ch) for ch, keys in topics.CHAPTERS if topic in keys), "")
    y = 40.0
    y += text_block(f"<span style='color:{accent.name()}'>mindz · {chapter}</span>", QRectF(0, y, W, 40), 11, accent)
    y += text_block(f"<b>{ui(lang, topic)}</b>", QRectF(0, y + 6, W, 90), 26, ink) + 12
    y += text_block(ui(lang, topic + "_sub"), QRectF(0, y, W, 50), 13, muted) + 24
    rows = "".join(f"<tr><td style='padding:3px 18px 3px 0; color:{muted.name()}'>{ui(lang, 'p_' + k)}</td>"
                   f"<td style='padding:3px 0'><b>{v}</b></td></tr>" for k, v in params.items() if k != "data")
    rows += (f"<tr><td style='padding:3px 18px 3px 0; color:{muted.name()}'>{ui(lang, 'data')}</td>"
             f"<td><b>{ui(lang, 'data_custom' if custom else 'data_builtin')}</b></td></tr>")
    y += text_block(f"<table>{rows}</table>", QRectF(0, y, W * 0.5, H * 0.4), 11, ink) + 18
    cover_img = render_image(view, len(trace) - 1, 1600)
    ir = QRectF(W * 0.52, 120, W * 0.48, W * 0.48 * view.VH / view.VW)
    p.drawImage(ir, cover_img)
    text_block(f"{ui(lang, 'pdf_steps', n=len(trace))} · {_dt.date.today().isoformat()}",
               QRectF(0, H - 80, W, 30), 9, muted)
    footer(1)
    pages = 1

    # ---- one page per step
    picks = report_frames(trace, topic, lang, every)
    for n, i in enumerate(picks):
        pdf.newPage()
        pages += 1
        fr = trace[i]
        title, body = phase(lang, fr.phase, **fr.extra)
        y = 0.0
        y += text_block(f"<span style='color:{muted.name()}'>{ui(lang, 'step')} {i + 1} / {len(trace)}</span>",
                        QRectF(0, y, W, 30), 9, muted)
        y += text_block(f"<b>{title}</b>", QRectF(0, y, W, 50), 16, ink) + 6
        dw = W * 0.62
        dh = dw * view.VH / view.VW
        with _Frame(view, i):
            p.save()
            p.translate(0, y)
            p.setClipRect(QRectF(0, 0, dw, dh))
            view.paint_into(p, dw, dh, grid=False, overlay=False)
            p.restore()
        x2 = dw + 24
        w2 = W - x2
        yy = y
        yy += text_block(body, QRectF(x2, yy, w2, H), 10.5, ink) + 10
        if fr.formula:
            esc = fr.formula.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
            yy += text_block(f"<span style='font-family:monospace'>{esc}</span>", QRectF(x2, yy, w2, H), 9, muted) + 12
        if explain and fr.concept in glossary.G:
            g = glossary.get(fr.concept, lang)
            yy += text_block(f"<b>{g['title']}</b>", QRectF(x2, yy, w2, 40), 11.5, accent) + 2
            yy += text_block(g["simple" if level == "simple" else "detail"], QRectF(x2, yy, w2, H - yy), 9.5, ink)
        footer(pages)
        if progress:
            progress(n + 1, len(picks))

    # ---- the question
    steps, quiz = lessons.lesson(topic, lang)
    if quiz:
        pdf.newPage()
        pages += 1
        y = 0.0
        y += text_block(f"<b>{ui(lang, 'question')}</b>", QRectF(0, y, W, 50), 16, ink) + 10
        y += text_block(quiz["q"], QRectF(0, y, W * 0.7, 80), 12, ink) + 12
        for k, o in enumerate(quiz["options"]):
            mark = "✔" if k == quiz["answer"] else "○"
            col = accent if k == quiz["answer"] else ink
            y += text_block(f"{mark}&nbsp;&nbsp;{o}", QRectF(16, y, W * 0.7, 40), 11, col) + 6
        y += 18
        y += text_block(f"<b>{ui(lang, 'tab_lesson')}</b>", QRectF(0, y, W, 40), 13, ink) + 6
        for k, st in enumerate(steps, 1):
            y += text_block(f"<b>{k}. {st['title']}</b> — {st['text']}", QRectF(0, y, W * 0.85, 120), 10, ink) + 4
        footer(pages)
    p.end()
    return pages


# ------------------------------------------------------------------ sessions
def session_dict(*, topic: str, lang: str, params: dict, data: dict, index: int, level: str) -> dict:
    return {"app": "mindz", "format": SESSION_FORMAT, "version": __version__,
            "saved": _dt.datetime.now().isoformat(timespec="seconds"), "topic": topic, "lang": lang, "level": level,
            "index": index, "params": params, "data": data}


def save_session(path: str, session: dict) -> None:
    Path(path).write_text(json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8")


def load_session(path: str) -> dict:
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(s, dict) or s.get("app") != "mindz" or s.get("topic") not in topics.TOPICS:
        raise ValueError("not a mindz session")
    s.setdefault("params", {})
    s.setdefault("data", {})
    return s


def image_to_gray(path: str):
    """Grey pixels (0…255, rows of numbers) of an image file, through Qt so no extra library is needed."""
    img = QImage(path)
    if img.isNull():
        raise ValueError(path)
    img = img.convertToFormat(QImage.Format.Format_Grayscale8).scaled(
        100, 100, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    rows = []
    for y in range(img.height()):
        rows.append([QColor(img.pixel(x, y)).red() for x in range(img.width())])
    return rows


__all__ = ["render_image", "save_png", "save_svg", "save_gif", "save_mp4", "save_pdf", "ffmpeg_path",
           "session_dict", "save_session", "load_session", "image_to_gray", "report_frames"]
