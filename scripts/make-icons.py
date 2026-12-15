"""Generate the app icons from assets/icon.png (1024x1024 RGBA).

Writes:
  internal/ui/web/favicon.png         64 px browser favicon
  internal/ui/web/favicon.ico         tray icon (idle) and the source of the exe icon
  internal/ui/web/favicon-active.ico  tray icon while a model is served (green dot)
  cmd/infer-hub/rsrc_windows_amd64.syso  exe icon resource, linked by `go build`

Usage: python scripts/make-icons.py   (needs Pillow)
"""
import io
import os
import struct

from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SIZES = [16, 20, 24, 32, 40, 48, 64, 256]
CROP = (45, 45, 979, 979)  # the rounded square, without most of the transparent margin
SS = 4  # supersampling for the dot


def path(*p):
    return os.path.join(ROOT, *p)


def base(src, size):
    return src.crop(CROP).resize((size, size), Image.LANCZOS)


def with_dot(img):
    """Green status dot with a dark ring in the bottom-right corner."""
    size = img.width
    d = max(6, round(size * 0.46))  # dot diameter incl. ring
    ring = max(1, round(d * 0.14))
    layer = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
    g = ImageDraw.Draw(layer)
    x1 = y1 = size * SS
    x0 = y0 = x1 - d * SS
    g.ellipse((x0, y0, x1 - 1, y1 - 1), fill=(15, 23, 42, 255))
    r = ring * SS
    g.ellipse((x0 + r, y0 + r, x1 - 1 - r, y1 - 1 - r), fill=(34, 197, 94, 255))
    out = img.copy()
    out.alpha_composite(layer.resize((size, size), Image.LANCZOS))
    return out


def write_ico(imgs, file):
    """ICO with one PNG entry per image (works for the tray, browsers and RT_ICON)."""
    blobs = []
    for im in imgs:
        b = io.BytesIO()
        im.save(b, "PNG", optimize=True)
        blobs.append(b.getvalue())
    out = struct.pack("<HHH", 0, 1, len(imgs))
    off = 6 + 16 * len(imgs)
    for im, b in zip(imgs, blobs):
        w = im.width if im.width < 256 else 0
        out += struct.pack("<BBBBHHII", w, w, 0, 0, 1, 32, len(b), off)
        off += len(b)
    out += b"".join(blobs)
    with open(file, "wb") as f:
        f.write(out)
    return out


def write_syso(ico, file):
    """COFF object with a .rsrc section: RT_GROUP_ICON 1 and its RT_ICON images (amd64)."""
    n = struct.unpack_from("<H", ico, 4)[0]
    entries = [struct.unpack_from("<BBBBHHII", ico, 6 + 16 * i) for i in range(n)]
    images = [ico[e[7]:e[7] + e[6]] for e in entries]
    group = struct.pack("<HHH", 0, 1, n) + b"".join(
        struct.pack("<BBBBHHIH", *e[:7], i + 1) for i, e in enumerate(entries))

    RT_ICON, RT_GROUP_ICON, LANG = 3, 14, 0x0409
    # (type, id, data) in tree order
    leaves = [(RT_ICON, i + 1, img) for i, img in enumerate(images)] + [(RT_GROUP_ICON, 1, group)]
    types = [RT_ICON, RT_GROUP_ICON]

    def dirsize(k):
        return 16 + 8 * k

    # layout: root dir, type dirs, lang dirs, data entries, data
    root_off = 0
    type_offs, off = {}, dirsize(len(types))
    for t in types:
        type_offs[t] = off
        off += dirsize(sum(1 for l in leaves if l[0] == t))
    lang_offs = []
    for _ in leaves:
        lang_offs.append(off)
        off += dirsize(1)
    entry_offs = []
    for _ in leaves:
        entry_offs.append(off)
        off += 16
    data_offs = []
    for l in leaves:
        off = (off + 7) & ~7
        data_offs.append(off)
        off += len(l[2])
    sec = bytearray(off)

    def put_dir(at, ents):
        struct.pack_into("<IIHHHH", sec, at, 0, 0, 0, 0, 0, len(ents))
        for i, (ident, target) in enumerate(ents):
            struct.pack_into("<II", sec, at + 16 + 8 * i, ident, target)

    put_dir(root_off, [(t, type_offs[t] | 0x80000000) for t in types])
    for t in types:
        put_dir(type_offs[t], [(l[1], lang_offs[i] | 0x80000000) for i, l in enumerate(leaves) if l[0] == t])
    relocs = []
    for i, l in enumerate(leaves):
        put_dir(lang_offs[i], [(LANG, entry_offs[i])])
        struct.pack_into("<IIII", sec, entry_offs[i], data_offs[i], len(l[2]), 0, 0)
        relocs.append(entry_offs[i])  # OffsetToData is an RVA: relocate against .rsrc
        sec[data_offs[i]:data_offs[i] + len(l[2])] = l[2]

    raw_ptr = 20 + 40
    reloc_ptr = raw_ptr + len(sec)
    sym_ptr = reloc_ptr + 10 * len(relocs)
    out = struct.pack("<HHIIIHH", 0x8664, 1, 0, sym_ptr, 1, 0, 0)
    out += struct.pack("<8sIIIIIIHHI", b".rsrc", 0, 0, len(sec), raw_ptr, reloc_ptr, 0,
                       len(relocs), 0, 0x40000040)
    out += bytes(sec)
    for r in relocs:
        out += struct.pack("<IIH", r, 0, 3)  # IMAGE_REL_AMD64_ADDR32NB
    out += struct.pack("<8sIhHBB", b".rsrc", 0, 1, 0, 3, 0)  # static section symbol
    out += struct.pack("<I", 4)  # empty string table
    with open(file, "wb") as f:
        f.write(out)


def main():
    src = Image.open(path("assets", "icon.png")).convert("RGBA")
    idle = [base(src, s) for s in SIZES]
    active = [with_dot(im) for im in idle]
    base(src, 64).save(path("internal", "ui", "web", "favicon.png"), optimize=True)
    ico = write_ico(idle, path("internal", "ui", "web", "favicon.ico"))
    write_ico(active, path("internal", "ui", "web", "favicon-active.ico"))
    write_syso(ico, path("cmd", "infer-hub", "rsrc_windows_amd64.syso"))
    # previews for a quick look
    prev = Image.new("RGBA", (sum(SIZES[:-1]) + 10 * len(SIZES), 2 * 64 + 10), (240, 240, 240, 255))
    x = 0
    for a, b in zip(idle[:-1], active[:-1]):
        prev.alpha_composite(a, (x, 0))
        prev.alpha_composite(b, (x, 70))
        x += a.width + 10
    os.makedirs(path("dist"), exist_ok=True)
    prev.save(path("dist", "icons-preview.png"))


if __name__ == "__main__":
    main()
