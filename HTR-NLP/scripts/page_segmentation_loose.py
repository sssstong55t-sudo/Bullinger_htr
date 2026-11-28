"""Split a manuscript page into line boxes with a horizontal ink profile.

Simple on purpose: works for fairly straight lines with white space between them.
A second pass can separate lighter left-margin ink on color scans.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage


def _runs(active):
    edges = np.flatnonzero(np.diff(np.asarray(active, dtype=np.int8), prepend=0, append=0))
    return list(zip(edges[::2], edges[1::2]))


def _paper_bounds(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the main bright sheet and inset past irregular scan edges."""
    height, width = gray.shape
    center = gray[height // 4 : height - height // 4, width // 4 : width - width // 4]
    paper = gray >= 0.72 * np.median(center)
    # Isolated bright pixels/strips outside the sheet must not extend its bounds.
    rows = _runs(paper.mean(axis=1) > 0.60)
    cols = _runs(paper.mean(axis=0) > 0.60)
    if not rows or not cols:
        return 0, 0, width, height
    top, bottom = max(rows, key=lambda run: run[1] - run[0])
    left, right = max(cols, key=lambda run: run[1] - run[0])
    if bottom - top < height // 2 or right - left < width // 2:
        return 0, 0, width, height
    xpad, ypad = round(width * .008), round(height * .008)
    left = left + xpad if left else 0
    right = right - xpad if right < width else width
    top = top + ypad if top else 0
    bottom = bottom - ypad if bottom < height else height
    if left >= right or top >= bottom:
        return 0, 0, width, height
    return left, top, right, bottom


def _split_tall(start: int, end: int, profile: np.ndarray, typical: float) -> list[tuple[int, int]]:
    """Cut a band that holds several touching lines at its emptiest rows."""
    count = round((end - start) / typical)
    if count < 2:
        return [(start, end)]
    cuts, reach = [start], max(1, int(typical / 3))
    for i in range(1, count):
        target = start + int(i * (end - start) / count)
        lo, hi = max(cuts[-1] + 1, target - reach), min(end - 1, target + reach)
        cuts.append(lo + int(np.argmin(profile[lo : hi + 1])) if hi > lo else target)
    cuts.append(end)
    return list(zip(cuts[:-1], cuts[1:]))


def _join_line_fragments(bands, typical, pitch):
    """Join short neighboring bands when their total height fits one line."""
    joined = [bands[0]]
    for start, end in bands[1:]:
        prev_start, prev_end = joined[-1]
        short_fragment = min(prev_end - prev_start, end - start) <= .70 * typical
        if (short_fragment and start - prev_end <= .45 * typical
                and end - prev_start <= .83 * pitch):
            joined[-1] = (prev_start, end)
        else:
            joined.append((start, end))
    return joined


def _deskew_offsets(ink: np.ndarray) -> np.ndarray:
    """Align a mildly slanted page for line detection, retaining column offsets."""
    height, width = ink.shape
    ys, xs = np.nonzero(ink)
    columns = np.arange(width) - width // 2
    offsets = np.zeros(width, dtype=int)
    best = 0.0
    for slope in (0, -.0125, .0125, -.025, .025, -.0375, .0375, -.05, .05):
        shifts = np.rint(columns * slope).astype(int)
        rows = ys - shifts[xs]
        profile = np.bincount(rows + width, minlength=height + 2 * width)
        profile = ndimage.gaussian_filter1d(profile.astype(float), sigma=1.5)
        score = np.dot(profile, profile) * (1 - 2 * abs(slope))
        if score > best:
            best, offsets = score, shifts
    return offsets


def _shift_ink(ink, offsets):
    ys, xs = np.nonzero(ink)
    rows = ys - offsets[xs]
    height = ink.shape[0]
    inside = (rows >= 0) & (rows < height)
    result = np.zeros_like(ink)
    result[rows[inside], xs[inside]] = True
    return result


def _trace_polygon(ink, left, top, right, bottom, offsets, line_height, limits):
    """Follow the local ink center and estimate a top and bottom edge."""
    height, _ = ink.shape
    top_limit, bottom_limit = limits
    center = (top + bottom - 1) / 2
    reach = max(3, round(line_height * .40))
    candidates = np.arange(max(top_limit, round(center) - reach),
                           min(bottom_limit, round(center) + reach + 1))
    step = max(5, round(line_height * 1.4))
    xs = np.linspace(left, right - 1, max(2, 1 + (right - left) // step)).astype(int)
    row_min = max(top_limit, top - reach)
    row_max = min(bottom_limit, bottom + reach)
    profiles = []
    for x in xs:
        stripe = ink[row_min:row_max, max(left, x - step):min(right, x + step + 1)]
        profiles.append(stripe.sum(axis=1))
    profiles = np.asarray(profiles)
    smooth = ndimage.gaussian_filter1d(profiles.astype(float),
                                      sigma=max(1, line_height * .14), axis=1)
    strength = np.maximum(smooth.max(axis=1, keepdims=True), 1)
    emissions = smooth[:, candidates - row_min] / strength
    emissions -= .20 * ((candidates - center) / reach) ** 2

    # Penalize abrupt jumps in y between adjacent windows.
    transition = .28 * ((candidates[:, None] - candidates) / reach) ** 2
    links = []
    scores = emissions[0]
    for emission in emissions[1:]:
        choices = scores[:, None] - transition
        links.append(choices.argmax(axis=0))
        scores = emission + choices.max(axis=0)
    state = int(scores.argmax())
    path = [state]
    for link in reversed(links):
        state = int(link[state])
        path.append(state)
    centers = candidates[path[::-1]]

    upper, lower = [], []
    ys = np.arange(row_min, row_max)
    half = max(3, line_height * .85)
    margin = max(2, round(line_height * .15))
    for cy, profile in zip(centers, profiles):
        weights = profile * (np.abs(ys - cy) <= half)
        if weights.sum() > 0:
            cdf = np.cumsum(weights)
            low, high = ys[np.searchsorted(cdf, cdf[-1] * np.array([.04, .96]))]
        else:
            low, high = cy - half / 2, cy + half / 2
        upper.append(min(low - margin, cy - .90 * line_height))
        lower.append(max(high + margin, cy + .90 * line_height))
    upper = np.clip(ndimage.median_filter(upper, size=3), top_limit, bottom_limit - 1)
    lower = np.clip(ndimage.median_filter(lower, size=3), top_limit, bottom_limit - 1)
    upper = np.clip(upper.astype(int) + offsets[xs], 0, height - 1)
    lower = np.clip(np.ceil(lower).astype(int) + offsets[xs], 0, height - 1)
    return list(zip(xs, upper)) + list(zip(xs[::-1], lower[::-1]))


def find_lines(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Return the deskew variant's rectangular line boxes."""
    return _find_lines(image, trace=False)


def find_line_polygons(image: Image.Image) -> list[list[tuple[int, int]]]:
    """Return tracked line polygons in the input image's pixel coordinates."""
    return _find_lines(image, trace=True)


def _whole_image(width, height, trace):
    if trace:
        return [[(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]]
    return [(0, 0, width, height)]


def _find_lines(image: Image.Image, trace: bool):
    """Line boxes (left, top, right, bottom) in reading order, top to bottom.

    A wide, already cropped single-line image is preserved whole.
    """
    gray = ImageOps.grayscale(image)
    width, height = gray.size
    # Analyse at a consistent scale, but keep the output crops at full resolution.
    scale = min(1.0, 1800 / max(width, height))
    if scale < 1:
        gray = gray.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                           Image.Resampling.LANCZOS)
    w, h = gray.size
    left_edge, top_edge, right_edge, bottom_edge = _paper_bounds(np.asarray(gray))
    paper = gray.crop((left_edge, top_edge, right_edge, bottom_edge))
    pixels = np.asarray(paper, dtype=np.int16)
    background = np.asarray(paper.filter(ImageFilter.GaussianBlur(max(2, w / 125))),
                            dtype=np.int16)
    contrast = background - pixels
    threshold = max(12, float(np.percentile(contrast, 99.5)) * .28)
    ink = contrast >= threshold
    faint = contrast >= max(8, threshold * .62)
    faint[:, faint.mean(axis=0) > .42] = False
    faint[faint.mean(axis=1) > .72, :] = False
    faint &= ndimage.uniform_filter(faint.astype(np.float32),
                                    size=(max(3, h // 120), max(7, w // 25))) > .06
    if scale < 1:
        # Thick background, seals, long creases and isolated specks do not
        # contribute to the projection used to locate handwriting.
        labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        keep = np.zeros(count + 1, dtype=bool)
        for label, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
            cw, ch = xs.stop - xs.start, ys.stop - ys.start
            keep[label] = (sizes[label] >= max(3, w // 350)
                           and cw <= w * .16 and ch <= h * .04
                           and sizes[label] <= w * h * .001
                           and cw <= 9 * ch and ch <= 13 * cw)
        ink = keep[labels]
        # A text line has clusters of strokes at nearby x positions.
        density = ndimage.uniform_filter(ink.astype(np.float32),
                                        size=(max(3, h // 120), max(7, w // 25)))
        ink &= density > .11
    ink[:, ink.mean(axis=0) > .42] = False
    ink[ink.mean(axis=1) > .72, :] = False
    paper_h, paper_w = ink.shape
    offsets = np.zeros(paper_w, dtype=int)
    if scale < 1:
        offsets = _deskew_offsets(ink)
        ink = _shift_ink(ink, offsets)
        faint = _shift_ink(faint, offsets)
    window = max(1, min(paper_h, h // 230))
    kernel = np.ones(window) / window
    profile = np.convolve(ink.sum(axis=1), kernel, mode="same")
    bands = []
    if profile.any():
        cutoff = max(2, .004 * paper_w, .22 * np.percentile(profile[profile > 0], 95))
        bands = _runs(profile > cutoff)
    faint_profile = np.convolve(faint.sum(axis=1), kernel, mode="same")
    if not bands:
        profile = faint_profile
        bands = _runs(profile > max(3, .012 * paper_w))
    if not bands:
        return []
    if width >= 3 * height and scale == 1 and len(bands) <= 2 and bands[-1][1] - bands[0][0] < h / 6:
        return _whole_image(width, height, trace)
    typical = float(np.median([b - a for a, b in bands]))
    bands = [(a, b) for a, b in bands if b - a >= max(2, .35 * typical)]
    if not bands:
        return []
    typical = float(np.median([b - a for a, b in bands]))
    centers = np.array([(a + b) / 2 for a, b in bands])
    spacings = np.diff(centers)
    regular = spacings[spacings >= 1.45 * typical]
    pitch = float(np.median(regular)) if regular.size else 2 * typical
    joined = _join_line_fragments(bands, typical, pitch)
    repaired = set(joined) - set(bands)
    bands = [part for a, b in joined
             for part in _split_tall(a, b, profile, max(typical, .65 * pitch))]
    if len(bands) == 1 and width >= 3 * height:
        return _whole_image(width, height, trace)

    # Recover coherent faint bands in gaps, away from nearby ascenders.
    recovered = []
    gap_margin = max(2, round(.75 * typical))
    for previous, following in zip([(0, 0)] + bands, bands + [(paper_h, paper_h)]):
        start = previous[1] + (gap_margin if previous[1] else 0)
        stop = following[0] - (gap_margin if following[0] < paper_h else 0)
        if start >= stop:
            continue
        for a, b in _runs(faint_profile[start:stop] >= max(4, .018 * paper_w)):
            band = (start + a, start + b)
            if b - a < max(2, .60 * typical):
                continue
            center = sum(band) / 2
            columns = np.flatnonzero(faint[band[0]:band[1]].any(axis=0))
            short = columns[-1] - columns[0] < .25 * paper_w
            separated = min(abs(center - (x + y) / 2) for x, y in bands) >= .65 * pitch
            if short or separated:
                recovered.append(band)
    bands = sorted(bands + recovered)
    ink |= faint
    pad = max(2, int(.40 * typical))
    boundaries = [0]
    for (_, prev_bottom), (next_top, _) in zip(bands, bands[1:]):
        boundaries.append((prev_bottom + next_top) // 2)
    boundaries.append(paper_h)
    boxes = []
    for i, (top, bottom) in enumerate(bands):
        top_limit, bottom_limit = boundaries[i:i + 2]
        repaired_line = (top, bottom) in repaired
        if repaired_line:
            top, bottom = top_limit, bottom_limit
        else:
            top = max(top_limit, top - pad)
            bottom = min(bottom_limit, bottom + pad)
        cols = np.flatnonzero(ink[top:bottom].sum(axis=0) >= min(2, bottom - top))
        if not cols.size:
            continue
        left = max(0, int(cols[0]) - 2 * pad)
        right = min(paper_w, int(cols[-1]) + 1 + 2 * pad)
        if trace:
            if repaired_line:
                # A fragment at one end can lie far from the line's global
                # center. Keep the entire strip between its two neighbors.
                xs = np.unique(np.append(np.arange(left, right, max(4, round(typical))), right - 1))
                upper = np.clip(top + offsets[xs], 0, paper_h - 1)
                lower = np.clip(bottom - 1 + offsets[xs], 0, paper_h - 1)
                polygon = list(zip(xs, upper)) + list(zip(xs[::-1], lower[::-1]))
            else:
                polygon = _trace_polygon(ink, left, top, right, bottom, offsets, typical,
                                         (top_limit, bottom_limit))
            boxes.append([
                (min(width - 1, round((left_edge + x) * width / w)),
                 min(height - 1, round((top_edge + y) * height / h)))
                for x, y in polygon
            ])
            continue
        line_offsets = offsets[left:right]
        top = max(0, top + int(line_offsets.min()))
        bottom = min(paper_h, bottom + int(line_offsets.max()))
        boxes.append((
            (left_edge + left) * width // w,
            (top_edge + top) * height // h,
            ((left_edge + right) * width + w - 1) // w,
            ((top_edge + bottom) * height + h - 1) // h,
        ))
    return boxes


def upright_page(image):
    """Apply EXIF orientation and composite transparency onto paper white."""
    oriented = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", oriented.size, "white")
    return Image.alpha_composite(background, oriented).convert("RGB")


def split_page(image: Image.Image) -> list[tuple[tuple[int, int, int, int], Image.Image]]:
    """Return (box, RGB crop) pairs in top-to-bottom order.

    Coordinates refer to the EXIF-oriented page; right/bottom are exclusive.
    Transparent pixels are composited onto white before finding ink.
    """
    page = upright_page(image)
    return [(box, page.crop(box)) for box in find_lines(page)]


def _polygon_crop(page, polygon):
    xs, ys = zip(*polygon)
    left, top, right, bottom = min(xs), min(ys), max(xs) + 1, max(ys) + 1
    box = (left, top, right, bottom)
    crop = page.crop(box)
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in polygon], fill=255)
    return box, Image.composite(crop, Image.new("RGB", crop.size, "white"), mask)


PAGE_READING_ORDER = "body top-to-bottom, then left marginalia top-to-bottom"


def _margin_ink(page, include_dark):
    """Separate light brown annotations and, on wide gutters, dark ink."""
    gray = ImageOps.grayscale(page)
    pixels = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.GaussianBlur(max(2, page.width / 125))),
                            dtype=np.int16)
    rgb = np.asarray(page, dtype=np.int16)
    paper = float(np.median(pixels))
    contrast = background - pixels
    warm = ((contrast >= max(12, .105 * paper))
            & (pixels >= .56 * paper)
            & (rgb[:, :, 0] - rgb[:, :, 2] >= .15 * paper))
    dark = (contrast >= .16 * paper) & (pixels < .56 * paper) if include_dark else None
    return warm, dark


def _left_marginal_lines(page, body_polygons):
    """Extract small, clustered lines of lighter ink near the left edge."""
    if len(body_polygons) < 6:
        return []
    scale = min(1., 1800 / max(page.size))
    width, height = (round(value * scale) for value in page.size)
    sample = page.resize((width, height), Image.Resampling.LANCZOS)
    left = round(.04 * width)
    nominal_width = round(.18 * width) - left
    top = max(0, min(y for _, y in body_polygons[2])) * scale
    bottom = max(y for _, y in body_polygons[-2]) * scale

    # A repeated inset across body lines identifies a wider writing gutter.
    # Discard outlying starts such as headings or lines already touching notes.
    starts = [min(x for x, _ in polygon) / page.width for polygon in body_polygons]
    inset_starts = [x for x in starts if .18 <= x <= .36]
    inset = float(np.median(inset_starts)) if inset_starts else 0
    wide = sum(abs(x - inset) <= .025 for x in inset_starts) >= max(4, len(starts) // 3)
    right = round((inset + .028 if wide else .18) * width)
    warm, dark = _margin_ink(sample, include_dark=wide)
    notes = _marginal_bands(page, warm[:, left:right], left, top, bottom,
                            scale, nominal_width, anchor=round((inset - .025) * width) if wide else None)
    if wide:
        # Dark pen strokes count only in the clear gutter, before the body
        # column. Keep light-ink detections where the two passes overlap.
        dark_right = round((inset - .014) * width)
        dark_notes = _marginal_bands(page, dark[:, left:dark_right], left, top, bottom,
                                     scale, nominal_width, dark_ink=True)
        notes += [note for note in dark_notes
                  if all(note[0][3] <= other[0][1] or note[0][1] >= other[0][3] for other in notes)]
    return sorted(notes, key=lambda note: note[0][1])


def _marginal_bands(page, ink, left, top, bottom, scale, nominal_width, *, anchor=None, dark_ink=False):
    height, _ = ink.shape
    width = round(page.width * scale)
    right = left + ink.shape[1]
    sigma = max(1., width / 900)
    profile = ndimage.gaussian_filter1d(ink.sum(axis=1).astype(float), sigma=sigma)
    floor = .025 if dark_ink else (.07 if anchor is not None else .057)
    bands = _runs(profile >= floor * nominal_width)
    notes = []
    for index, (start, stop) in enumerate(bands):
        if (start < top or stop > bottom
                or not .003 * height <= stop - start <= .032 * height
                or profile[start:stop].max() < .09 * nominal_width):
            continue
        padding = max(2, round(height * .004))
        upper = (bands[index - 1][1] + start) // 2 if index else 0
        lower = (bands[index + 1][0] + stop) // 2 if index + 1 < len(bands) else height
        start, stop = max(upper, start - padding), min(lower, stop + padding)
        column_mass = ink[start:stop].sum(axis=0)
        dense = ndimage.gaussian_filter1d(column_mass.astype(float), sigma=sigma) >= 1.1
        # Bridge letter spacing but ignore scattered fragments farther right.
        groups = _runs(ndimage.binary_closing(dense, structure=np.ones(max(3, round(.04 * nominal_width)))))
        if not groups:
            continue
        first, last = max(groups, key=lambda group: column_mass[group[0]:group[1]].sum())
        if last - first < .10 * nominal_width:
            continue
        if anchor is None and ink.shape[1] - last < .03 * nominal_width:
            continue
        if anchor is not None and left + first > anchor:
            continue
        x0 = max(left, left + first - 4)
        x1 = min(right, left + last + 4)
        box = tuple(round(value / scale) for value in (x0, start, x1, stop))
        x0, y0, x1, y1 = box
        crop = page.crop(box)
        # Use the page-scale background radius on this small crop by mapping
        # the already classified ink back to the source coordinates.
        mask = Image.fromarray(ink[start:stop, round(x0 * scale) - left:round(x1 * scale) - left])
        mask = mask.resize(crop.size, Image.Resampling.NEAREST)
        crop = Image.composite(crop, Image.new("RGB", crop.size, "white"), mask)
        polygon = [(x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1)]
        notes.append((box, crop, polygon, "left_marginalia"))
    return notes


def crop_page_lines(page):
    """Return body crops followed by independently masked marginal lines."""
    polygons = find_line_polygons(page)
    body = [(*_polygon_crop(page, polygon), polygon, "body") for polygon in polygons]
    return body + _left_marginal_lines(page, polygons)


def export_page(source, output_dir, *, contours=True):
    """Export PNG lines, manifest.json and preview.png into a new directory.

    No recognition model is loaded. Existing destinations are never overwritten.
    """
    import json
    from pathlib import Path

    source, output_dir = Path(source), Path(output_dir)
    with Image.open(source) as image:
        page = upright_page(image)
    if contours:
        lines = crop_page_lines(page)
    else:
        lines = [(box, page.crop(box), None, "body") for box in find_lines(page)]
    output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    preview = page.copy()
    draw = ImageDraw.Draw(preview)
    for number, (box, crop, polygon, region) in enumerate(lines, 1):
        filename = f"line_{number:04d}.png"
        crop.save(output_dir / filename)
        records.append({"line_id": f"line_{number:04d}", "image": filename, "bbox": list(box), "region": region})
        left, top, right, bottom = box
        if polygon is None:
            draw.rectangle((left, top, right - 1, bottom - 1), outline="red", width=2)
        else:
            records[-1]["polygon"] = [list(point) for point in polygon]
            draw.line(polygon + [polygon[0]], fill="purple" if region == "left_marginalia" else "red", width=2)
        draw.text((left, top), str(number), fill="blue")
    preview.save(output_dir / "preview.png")
    manifest = {"source": str(source.resolve()), "page_size": list(page.size),
                "coordinate_system": "EXIF-oriented pixels; left, top, right, bottom; right/bottom exclusive",
                "reading_order": PAGE_READING_ORDER if contours else "top-to-bottom, single column",
                "lines": records}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Export ordered line images using the deskew variant.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contours", action=argparse.BooleanOptionalAction, default=True,
                        help="Trace and mask line polygons (default). Use --no-contours for rectangles.")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Missing image: {args.image}")
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    result = export_page(args.image, args.output_dir, contours=args.contours)
    print(f"Exported {len(result['lines'])} lines to {args.output_dir}")
