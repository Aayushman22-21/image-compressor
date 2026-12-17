#!/usr/bin/env python3
"""
Offline image compressor - shrink photos before uploading them to Supabase.

Runs fully on your own computer (no internet, no accounts). Needs only Pillow:

    pip install pillow pillow-heif      (pillow-heif is only needed for iPhone .heic photos)

Usage
-----
    python image_compressor.py                      # opens a simple window
    python image_compressor.py my_photos/           # compress a whole folder (recursive)
    python image_compressor.py a.jpg b.png          # compress specific files
    python image_compressor.py my_photos/ -f jpg -q 85 -m 2560

Originals are NEVER touched. Output goes to "<folder>_compressed" next to the
folder (or a "compressed" folder next to single files), or wherever you pass -o.

Quality notes
-------------
* Output format is your choice: jpg (default, opens everywhere), webp (about 30% smaller
  than jpg at the same quality) or keep. Whatever the input (HEIC, PNG, WebP, BMP...),
  jpg mode always gives you .jpg files.
* WebP at quality 88: a high-quality setting that is typically ~50% smaller
  than a camera JPEG with no visible difference at normal viewing size. All modern
  browsers/apps display WebP. Lower it (-q 80) for smaller files with slight softening
  of fine detail/noise; raise it (-q 92) for near-lossless.
* -m 2560 (resize longest side) is the biggest extra saving for 12MP+ phone photos
  and is invisible on screens; it is off by default so nothing is ever downscaled
  unless you ask.
* Colour profiles (e.g. iPhone Display-P3) and photo orientation are preserved.
* Location/camera metadata (EXIF) is stripped by default - smaller files and no
  GPS leaking into public buckets. Use --keep-metadata to retain it.
* If compressing would not save at least 5%, the original is copied unchanged,
  so you never get a worse-and-not-smaller file.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

try:  # optional: lets Pillow read iPhone HEIC/HEIF photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

Image.MAX_IMAGE_PIXELS = None  # these are your own files; don't trip on big panoramas

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
if HEIC_OK:
    EXTS |= {".heic", ".heif"}
HEIC_EXTS = {".heic", ".heif"}
SKIPPED_HEIC: list = []  # HEIC files seen while pillow-heif is missing
HEIC_HELP = "Found {n} HEIC photo(s) but skipped them. Run:  pip install pillow-heif   then try again."
MIN_SAVING = 0.05  # keep the original unless the new file is at least 5% smaller
DEFAULT_QUALITY = {"webp": 88, "jpeg": 88, "keep": 88}
SAME_EXT = {"jpeg": {".jpg", ".jpeg"}, "webp": {".webp"}, "png": {".png"}}


def norm_fmt(f: str) -> str:
    """Accept "jpg" as a friendly name for "jpeg"."""
    f = f.lower()
    return "jpeg" if f == "jpg" else f


OUT_EXT = {"webp": ".webp", "jpeg": ".jpg", "png": ".png"}


@dataclass
class Options:
    fmt: str = "jpeg"            # jpeg | webp | keep
    quality: int = 88            # 1-100 (ignored for PNG, which is lossless)
    max_side: int = 0            # 0 = keep full resolution
    out_dir: Path | None = None  # None = next to the originals
    keep_metadata: bool = False


@dataclass
class Result:
    src: Path
    dst: Path | None
    before: int
    after: int
    status: str  # "compressed" | "kept original" | "failed: ..."


# --------------------------------------------------------------------------- core

def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _has_alpha(im: Image.Image) -> bool:
    return im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info


def _target_format(src: Path, opts: Options) -> str:
    if opts.fmt in ("webp", "jpeg"):
        return opts.fmt
    return {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp",
            ".heic": "jpeg", ".heif": "jpeg"}.get(src.suffix.lower(), "png")


def _unique(path: Path, used: set, lock: threading.Lock) -> Path:
    with lock:
        cand, i = path, 1
        while cand in used:
            cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
            i += 1
        used.add(cand)
        return cand


def compress_file(src: Path, dst_dir: Path, opts: Options, used: set, lock: threading.Lock) -> Result:
    before = src.stat().st_size
    try:
        with Image.open(src) as im:
            if getattr(im, "is_animated", False):
                return _keep_original(src, dst_dir, before, used, lock)
            im.load()
            icc = im.info.get("icc_profile")
            im = ImageOps.exif_transpose(im)  # bake in the rotation, then metadata can go
            exif = im.getexif().tobytes() if opts.keep_metadata else b""

            if opts.max_side and max(im.size) > opts.max_side:
                im = im.copy()
                im.thumbnail((opts.max_side, opts.max_side), Image.LANCZOS)

            fmt = _target_format(src, opts)
            alpha = _has_alpha(im)
            if im.mode not in ("RGB", "RGBA", "L", "LA", "P", "1"):
                icc = None  # e.g. CMYK profile no longer matches after conversion
            if fmt == "jpeg":
                if alpha:  # JPEG has no transparency: flatten onto white
                    rgba = im.convert("RGBA")
                    flat = Image.new("RGB", im.size, "white")
                    flat.paste(rgba, mask=rgba.getchannel("A"))
                    im = flat
                elif im.mode != "RGB":
                    im = im.convert("RGB")
            elif fmt == "webp" and im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGBA" if alpha else "RGB")
            elif fmt == "png" and im.mode not in ("RGB", "RGBA", "L", "LA", "P", "1"):
                im = im.convert("RGBA" if alpha else "RGB")

            params: dict = {}
            if icc:
                params["icc_profile"] = icc
            if exif:
                params["exif"] = exif
            if fmt == "jpeg":
                params.update(quality=opts.quality, optimize=True, progressive=True)
                pil_format = "JPEG"
            elif fmt == "webp":
                params.update(quality=opts.quality, method=6)
                pil_format = "WEBP"
            else:
                params.update(optimize=True)
                pil_format = "PNG"

            buf = io.BytesIO()
            im.save(buf, pil_format, **params)
            data = buf.getvalue()

        already_target = src.suffix.lower() in SAME_EXT[fmt]
        if already_target and len(data) > before * (1 - MIN_SAVING):
            return _keep_original(src, dst_dir, before, used, lock)

        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = _unique(dst_dir / (src.stem + OUT_EXT[fmt]), used, lock)
        dst.write_bytes(data)
        return Result(src, dst, before, len(data), "compressed")
    except Exception as e:  # corrupt / unsupported file: report it, keep going
        return Result(src, None, before, 0, f"failed: {e}")


def _keep_original(src: Path, dst_dir: Path, before: int, used: set, lock: threading.Lock) -> Result:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = _unique(dst_dir / src.name, used, lock)
    shutil.copy2(src, dst)
    return Result(src, dst, before, before, "kept original")


def build_jobs(inputs, opts: Options):
    """Turn files/folders into (source file, destination folder) pairs."""
    jobs, seen = [], set()
    SKIPPED_HEIC.clear()
    out_base = Path(opts.out_dir).expanduser().resolve() if opts.out_dir else None
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            out_root = out_base / p.name if out_base else p.with_name(p.name + "_compressed")
            for f in sorted(p.rglob("*")):
                if f.is_file() and not HEIC_OK and f.suffix.lower() in HEIC_EXTS:
                    SKIPPED_HEIC.append(f)
                if (f.is_file() and f.suffix.lower() in EXTS and f not in seen
                        and out_root not in f.parents):
                    seen.add(f)
                    jobs.append((f, out_root / f.relative_to(p).parent))
        elif p.is_file() and not HEIC_OK and p.suffix.lower() in HEIC_EXTS:
            SKIPPED_HEIC.append(p)
        elif p.is_file() and p.suffix.lower() in EXTS and p not in seen:
            seen.add(p)
            jobs.append((p, out_base or p.parent / "compressed"))
    return jobs


def run_jobs(jobs, opts: Options, on_result=None, workers: int | None = None):
    used: set = set()
    lock = threading.Lock()

    def work(job):
        r = compress_file(job[0], job[1], opts, used, lock)
        if on_result:
            on_result(r)
        return r

    n = workers or min(4, os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(work, jobs))


def format_result(r: Result) -> str:
    if r.status == "compressed":
        pct = (r.after / r.before - 1) * 100
        sign = "+" if pct > 0 else "-"
        return f"{r.src.name}: {human(r.before)} -> {human(r.after)}  ({sign}{abs(pct):.0f}%)"
    if r.status == "kept original":
        return f"{r.src.name}: already small, copied unchanged ({human(r.before)})"
    return f"{r.src.name}: {r.status}"


def summarize(results) -> str:
    ok = [r for r in results if not r.status.startswith("failed")]
    before = sum(r.before for r in ok)
    after = sum(r.after for r in ok)
    failed = len(results) - len(ok)
    saved = (1 - after / before) * 100 if before else 0
    line = f"\nDone: {len(ok)} files, {human(before)} -> {human(after)}  (saved {human(before - after)}, {saved:.0f}%)"
    return line + (f"  [{failed} failed]" if failed else "")


# --------------------------------------------------------------------------- GUI

def run_gui() -> None:
    import queue
    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("Image Compressor (offline)")
    root.geometry("720x640")
    pad = {"padx": 10, "pady": 5}

    inputs: list[str] = []
    q: queue.Queue = queue.Queue()

    # input list
    frm = ttk.LabelFrame(root, text="1. Choose images or folders")
    frm.pack(fill="x", **pad)
    listbox = tk.Listbox(frm, height=5)
    listbox.pack(fill="x", padx=8, pady=6)
    btns = ttk.Frame(frm)
    btns.pack(fill="x", padx=8, pady=(0, 6))

    def add(paths):
        for p in paths:
            if p and p not in inputs:
                inputs.append(p)
                listbox.insert("end", p)

    ttk.Button(btns, text="Add folder...", command=lambda: add([filedialog.askdirectory()])).pack(side="left")
    ttk.Button(btns, text="Add images...", command=lambda: add(filedialog.askopenfilenames(
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.heic *.heif")]))).pack(side="left", padx=6)

    def clear():
        inputs.clear()
        listbox.delete(0, "end")
    ttk.Button(btns, text="Clear", command=clear).pack(side="left")

    # settings
    sf = ttk.LabelFrame(root, text="2. Settings")
    sf.pack(fill="x", **pad)
    fmt_var = tk.StringVar(value="jpg")
    qual_var = tk.IntVar(value=DEFAULT_QUALITY["jpeg"])
    side_var = tk.StringVar(value="0")
    meta_var = tk.BooleanVar(value=False)
    out_var = tk.StringVar(value="")

    ttk.Label(sf, text="Output format").grid(row=0, column=0, sticky="w", padx=8, pady=4)
    fmt_box = ttk.Combobox(sf, textvariable=fmt_var, state="readonly", width=12,
                           values=["jpg", "webp", "keep"])
    fmt_box.grid(row=0, column=1, sticky="w")
    ttk.Label(sf, text="webp = smallest | jpg = works everywhere | keep = same format as original",
              foreground="gray").grid(row=0, column=2, sticky="w", padx=8)

    ttk.Label(sf, text="Quality").grid(row=1, column=0, sticky="w", padx=8, pady=4)
    tk.Scale(sf, from_=50, to=100, orient="horizontal", variable=qual_var, length=220).grid(row=1, column=1, sticky="w")
    ttk.Label(sf, text="88 = high quality (default) | 80 = smaller, slightly softer | 92 = near-lossless",
              foreground="gray").grid(row=1, column=2, sticky="w", padx=8)

    ttk.Label(sf, text="Max side (px)").grid(row=2, column=0, sticky="w", padx=8, pady=4)
    ttk.Entry(sf, textvariable=side_var, width=8).grid(row=2, column=1, sticky="w")
    ttk.Label(sf, text="0 = keep full resolution. 2560 is plenty for most web use",
              foreground="gray").grid(row=2, column=2, sticky="w", padx=8)

    ttk.Label(sf, text="Output folder").grid(row=3, column=0, sticky="w", padx=8, pady=4)
    ttk.Entry(sf, textvariable=out_var, width=36).grid(row=3, column=1, columnspan=2, sticky="w")
    ttk.Button(sf, text="Browse...", command=lambda: out_var.set(filedialog.askdirectory() or out_var.get())
               ).grid(row=3, column=2, sticky="e", padx=8)
    ttk.Label(sf, text="(empty = '<folder>_compressed' next to your originals)",
              foreground="gray").grid(row=4, column=1, columnspan=2, sticky="w")
    ttk.Checkbutton(sf, text="Keep metadata (EXIF / GPS)", variable=meta_var
                    ).grid(row=5, column=0, columnspan=3, sticky="w", padx=8, pady=4)

    fmt_box.bind("<<ComboboxSelected>>", lambda _e: qual_var.set(DEFAULT_QUALITY[norm_fmt(fmt_var.get())]))

    # run
    bar = ttk.Progressbar(root, mode="determinate")
    bar.pack(fill="x", **pad)
    log = tk.Text(root, height=12, state="disabled")
    log.pack(fill="both", expand=True, **pad)

    def write(msg: str):
        log.configure(state="normal")
        log.insert("end", msg + "\n")
        log.see("end")
        log.configure(state="disabled")

    go = ttk.Button(root, text="Compress")

    def start():
        if not inputs:
            write("Add a folder or some images first.")
            return
        try:
            side = max(0, int(side_var.get() or 0))
        except ValueError:
            write("Max side must be a number (0 for no resize).")
            return
        opts = Options(fmt=norm_fmt(fmt_var.get()), quality=int(qual_var.get()), max_side=side,
                       out_dir=Path(out_var.get()) if out_var.get().strip() else None,
                       keep_metadata=meta_var.get())
        jobs = build_jobs(inputs, opts)
        if SKIPPED_HEIC:
            write(HEIC_HELP.format(n=len(SKIPPED_HEIC)))
        if not jobs:
            write("No supported images found.")
            return
        bar.configure(maximum=len(jobs), value=0)
        go.state(["disabled"])
        write(f"Compressing {len(jobs)} images...")

        def worker():
            res = run_jobs(jobs, opts, on_result=lambda r: q.put(("r", r)))
            q.put(("done", res))
        threading.Thread(target=worker, daemon=True).start()

    def poll():
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "r":
                    bar["value"] = bar["value"] + 1  # (step() would wrap back to 0 at the end)
                    write(format_result(payload))
                else:
                    write(summarize(payload))
                    go.state(["!disabled"])
        except queue.Empty:
            pass
        root.after(100, poll)

    go.configure(command=start)
    go.pack(pady=(0, 10))
    poll()
    root.mainloop()


# --------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Offline image compressor (originals are never modified).")
    ap.add_argument("paths", nargs="*", help="image files and/or folders (folders are searched recursively)")
    ap.add_argument("-f", "--format", choices=["jpg", "webp", "keep"], default="jpg",
                    help="output format: jpg (default), webp (smaller), keep (same as input)")
    ap.add_argument("-q", "--quality", type=int, help="1-100 (default: 88; 80 = smaller, 92 = near-lossless)")
    ap.add_argument("-m", "--max-side", type=int, default=0,
                    help="shrink so the longest side is at most this many px (default: off)")
    ap.add_argument("-o", "--out", help="output folder (default: <folder>_compressed next to the originals)")
    ap.add_argument("--keep-metadata", action="store_true", help="keep EXIF/GPS data (stripped by default)")
    ap.add_argument("--workers", type=int, help="parallel workers (default: up to 4)")
    ap.add_argument("--gui", action="store_true", help="open the window")
    args = ap.parse_args(argv)
    args.format = norm_fmt(args.format)

    if args.gui or not args.paths:
        try:
            run_gui()
            return 0
        except ImportError:
            ap.print_help()
            print("\n(tkinter isn't installed, so the window isn't available - use the command line above.)")
            return 1

    quality = args.quality if args.quality else DEFAULT_QUALITY[args.format]
    opts = Options(fmt=args.format, quality=max(1, min(100, quality)), max_side=max(0, args.max_side),
                   out_dir=Path(args.out) if args.out else None, keep_metadata=args.keep_metadata)
    jobs = build_jobs(args.paths, opts)
    if SKIPPED_HEIC:
        print("WARNING: " + HEIC_HELP.format(n=len(SKIPPED_HEIC)) + "\n")
    if not jobs:
        print("No supported images found (jpg, png, webp, bmp, tiff, heic).")
        return 1
    print(f"Compressing {len(jobs)} images ({opts.fmt}, quality {opts.quality})...\n")
    results = run_jobs(jobs, opts, on_result=lambda r: print(format_result(r), flush=True), workers=args.workers)
    print(summarize(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
