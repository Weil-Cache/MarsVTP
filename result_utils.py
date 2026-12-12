from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUTPUT_PREFIX = "inference_"

DEFAULT_CLASS_COLORS = np.array([
    [0, 0, 0],
    [230, 25, 75],
    [60, 180, 75],
    [255, 225, 25],
    [0, 130, 200],
    [245, 130, 48],
    [145, 30, 180],
    [70, 240, 240],
    [240, 50, 230],
    [210, 245, 60],
    [250, 190, 190],
    [0, 128, 128],
    [230, 190, 255],
    [170, 110, 40],
    [255, 250, 200],
    [128, 0, 0],
    [170, 255, 195],
    [0, 0, 128],
], dtype=np.uint8)


def _parse_rgb_color(value, key):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"visualization.class_colors['{key}'] must be an RGB list, for example [230, 25, 75]")
    rgb = [int(channel) for channel in value]
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"visualization.class_colors['{key}'] RGB values must be in [0, 255]")
    return rgb


def build_class_color_table(cfg=None, label_names=None):
    label_names = label_names or {}
    max_label = max([0] + [int(label) for label in label_names])
    table_size = max(len(DEFAULT_CLASS_COLORS), max_label + 1)
    color_table = np.zeros((table_size, 3), dtype=np.uint8)
    color_table[0] = DEFAULT_CLASS_COLORS[0]
    for label in range(1, table_size):
        color_idx = 1 + ((label - 1) % (len(DEFAULT_CLASS_COLORS) - 1))
        color_table[label] = DEFAULT_CLASS_COLORS[color_idx]

    configured = (cfg or {}).get("visualization", {}).get("class_colors", {})
    name_to_label = {str(name): int(label) for label, name in label_names.items()}
    for key, value in configured.items():
        if str(key).isdigit():
            label = int(key)
        elif str(key) in name_to_label:
            label = name_to_label[str(key)]
        else:
            continue
        if label >= len(color_table):
            extra = np.zeros((label - len(color_table) + 1, 3), dtype=np.uint8)
            color_table = np.vstack([color_table, extra])
        color_table[label] = _parse_rgb_color(value, key)
    return color_table


def prepare_result_dirs(cfg):
    dataset_name = cfg["dataset"]["name"]
    dataset_dir = Path(cfg["training"]["results_dir"]) / dataset_name
    result_dirs = {
        "dataset": str(dataset_dir),
        "pth": str(dataset_dir / "pth"),
        "png": str(dataset_dir / "png"),
        "txt": str(dataset_dir / "txt"),
    }
    for path in result_dirs.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    cfg["result_dirs"] = result_dirs
    return result_dirs


def _plot_font(size, bold=False):
    names = (
        "arialbd.ttf" if bold else "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_endmember_library_ssa_visualization(initialization, cfg, filename=None):
    """Plot aligned MICA reflectance and its Hapke-inverted SSA in one figure."""
    wavelengths = np.asarray(initialization.wavelengths_um, dtype=np.float64)
    reflectance = np.asarray(initialization.reflectance, dtype=np.float64)
    ssa = np.asarray(initialization.single_scattering_albedo, dtype=np.float64)
    labels = tuple(initialization.labels)
    roles = tuple(initialization.roles)

    if reflectance.shape != ssa.shape:
        raise ValueError(f"Reflectance shape {reflectance.shape} does not match SSA shape {ssa.shape}")
    if reflectance.ndim != 2 or reflectance.shape[1] != wavelengths.size:
        raise ValueError(
            f"Expected M x B spectra aligned to {wavelengths.size} wavelengths, got {reflectance.shape}"
        )
    if reflectance.shape[0] != len(labels) or len(labels) != len(roles):
        raise ValueError("Endmember labels, roles, reflectance, and SSA counts do not match")
    if not np.all(np.isfinite(reflectance)) or not np.all(np.isfinite(ssa)):
        raise ValueError("Reference reflectance or SSA contains NaN/Inf")

    count = reflectance.shape[0]
    columns = 3
    rows = (count + columns - 1) // columns
    width = 1800
    top = 170
    margin_x = 62
    gap_x = 28
    gap_y = 28
    panel_height = 300
    panel_width = (width - 2 * margin_x - (columns - 1) * gap_x) // columns
    height = top + rows * panel_height + (rows - 1) * gap_y + 70
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = {
        "title": _plot_font(32, bold=True),
        "subtitle": _plot_font(18),
        "panel": _plot_font(18, bold=True),
        "small": _plot_font(14),
        "axis": _plot_font(15),
    }

    dataset_name = str(cfg["dataset"]["name"])
    target_count = sum(role == "target" for role in roles)
    interference_count = count - target_count
    draw.text(
        (margin_x, 30),
        f"{dataset_name}: MICA reflectance and Hapke-inverted SSA endmembers",
        fill=(22, 29, 39),
        font=fonts["title"],
    )
    draw.text(
        (margin_x, 78),
        (
            f"{count} endpoints ({target_count} target + {interference_count} interference), "
            f"B={wavelengths.size}, mu0={initialization.mu0:.3f}, mu={initialization.mu:.3f}, "
            f"radiometric scale={initialization.radiometric_scale:.6g}"
        ),
        fill=(70, 80, 94),
        font=fonts["subtitle"],
    )
    draw.line((margin_x, 126, margin_x + 42, 126), fill=(42, 111, 176), width=4)
    draw.text((margin_x + 54, 126), "MICA reflectance / I/F (left axis)", fill=(42, 111, 176), font=fonts["axis"], anchor="lm")
    draw.line((560, 126, 602, 126), fill=(219, 124, 48), width=4)
    draw.text((614, 126), "Hapke inverse SSA (right axis)", fill=(190, 93, 25), font=fonts["axis"], anchor="lm")
    draw.text((width - margin_x, 126), "solid title = target   |   outlined title = interference", fill=(88, 97, 110), font=fonts["small"], anchor="rm")

    x_min = float(wavelengths[0])
    x_max = float(wavelengths[-1])
    x_ticks = [value for value in (0.5, 1.0, 2.0, 3.0, 3.9) if x_min <= value <= x_max]
    role_colors = {"target": (43, 123, 84), "interference": (130, 137, 148)}

    for index, (label, role, spectrum_r, spectrum_ssa) in enumerate(zip(labels, roles, reflectance, ssa)):
        row, column = divmod(index, columns)
        left = margin_x + column * (panel_width + gap_x)
        panel_top = top + row * (panel_height + gap_y)
        right = left + panel_width
        bottom = panel_top + panel_height
        plot = (left + 66, panel_top + 48, right - 62, bottom - 50)

        role_color = role_colors.get(role, (100, 100, 100))
        draw.rounded_rectangle((left, panel_top, right, bottom), radius=8, outline=(205, 211, 219), width=2)
        if role == "target":
            draw.rounded_rectangle((left + 12, panel_top + 9, left + 28, panel_top + 25), radius=3, fill=role_color)
        else:
            draw.rounded_rectangle((left + 12, panel_top + 9, left + 28, panel_top + 25), radius=3, outline=role_color, width=2)
        draw.text((left + 38, panel_top + 8), f"E{index + 1:02d}  {label}", fill=(29, 36, 46), font=fonts["panel"])
        draw.text((right - 12, panel_top + 11), role, fill=role_color, font=fonts["small"], anchor="ra")

        r_min = 0.0
        r_max = max(float(np.max(spectrum_r)) * 1.05, 1e-6)
        x_map = lambda value: plot[0] + (value - x_min) / (x_max - x_min) * (plot[2] - plot[0])
        r_map = lambda value: plot[3] - (value - r_min) / (r_max - r_min) * (plot[3] - plot[1])
        ssa_map = lambda value: plot[3] - float(value) * (plot[3] - plot[1])

        draw.rectangle(plot, outline=(119, 128, 140), width=1)
        for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot[3] - ratio * (plot[3] - plot[1])
            if ratio not in (0.0, 1.0):
                draw.line((plot[0], y, plot[2], y), fill=(229, 233, 238), width=1)
            draw.text((plot[0] - 7, y), f"{ratio * r_max:.2f}", fill=(42, 111, 176), font=fonts["small"], anchor="rm")
            draw.text((plot[2] + 7, y), f"{ratio:.2f}", fill=(190, 93, 25), font=fonts["small"], anchor="lm")
        for value in x_ticks:
            x = x_map(value)
            draw.line((x, plot[1], x, plot[3]), fill=(235, 238, 242), width=1)
            draw.text((x, plot[3] + 8), f"{value:g}", fill=(65, 73, 84), font=fonts["small"], anchor="ma")

        reflectance_points = [(x_map(w), r_map(value)) for w, value in zip(wavelengths, spectrum_r)]
        ssa_points = [(x_map(w), ssa_map(value)) for w, value in zip(wavelengths, spectrum_ssa)]
        draw.line(reflectance_points, fill=(42, 111, 176), width=3)
        draw.line(ssa_points, fill=(219, 124, 48), width=3)
        draw.text(((plot[0] + plot[2]) // 2, bottom - 9), "Wavelength (um)", fill=(52, 60, 71), font=fonts["axis"], anchor="ma")

    filename = filename or f"{dataset_name}_library_reflectance_and_ssa.png"
    output_path = Path(cfg["result_dirs"]["png"]) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path


def append_log(cfg, message):
    log_path = Path(cfg["result_dirs"]["txt"]) / f"log_{cfg['dataset']['name']}.txt"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def save_model_checkpoint(
    model,
    cfg,
    epoch,
    metrics=None,
    filename=None,
    prototype_bank=None,
    class_visual=None,
    class_abundance=None,
    class_names=None,
    prompts=None,
):
    import torch

    dataset_name = cfg["dataset"]["name"]
    pth_dir = Path(cfg["result_dirs"]["pth"])
    pth_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "dataset": dataset_name,
        "model_state_dict": model.state_dict(),
        "prototype_bank": prototype_bank.detach().cpu() if prototype_bank is not None else None,
        "class_visual_memory": (
            class_visual.detach().cpu() if class_visual is not None else None
        ),
        "class_abundance_memory": (
            class_abundance.detach().cpu() if class_abundance is not None else None
        ),
        "args": cfg,
        "config": cfg,
        "class_names": class_names or [],
        "prompts": prompts or [],
        "metrics": metrics or {},
    }
    save_path = pth_dir / (filename or f"{dataset_name}_epoch_{epoch:03d}.pth")
    torch.save(checkpoint, save_path)
    return save_path


def save_prototype_checkpoint(
    cfg,
    epoch,
    prototype_bank,
    class_visual,
    class_abundance,
    metrics=None,
    filename=None,
    class_names=None,
    prompts=None,
    prototype_momentum=None,
):
    import torch

    dataset_name = cfg["dataset"]["name"]
    pth_dir = Path(cfg["result_dirs"]["pth"])
    pth_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "dataset": dataset_name,
        "prototype_bank": prototype_bank.detach().cpu(),
        "class_visual_memory": class_visual.detach().cpu(),
        "class_abundance_memory": class_abundance.detach().cpu(),
        "prototype_momentum": prototype_momentum,
        "config": cfg,
        "class_names": class_names or [],
        "prompts": prompts or [],
        "metrics": metrics or {},
    }
    save_path = pth_dir / (filename or f"{dataset_name}_prototype_bank.pth")
    torch.save(checkpoint, save_path)
    return save_path


def colorize_label_map(label_map, cfg=None, label_names=None):
    color_table = build_class_color_table(cfg, label_names)
    color_map = np.zeros(label_map.shape + (3,), dtype=np.uint8)
    for label in np.unique(label_map):
        label = int(label)
        if label == 0:
            continue
        if label >= len(color_table):
            color_idx = 1 + ((label - 1) % (len(DEFAULT_CLASS_COLORS) - 1))
            color = DEFAULT_CLASS_COLORS[color_idx]
        else:
            color = color_table[label]
        color_map[label_map == label] = color
    return color_map


def save_classification_map(label_map, label_names, cfg, filename):
    """Save a label map as a same-size RGB image without annotations."""
    label_map = np.asarray(label_map)
    if label_map.ndim != 2:
        raise ValueError(f"Expected a 2D label map, got shape {label_map.shape}")

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        colorize_label_map(label_map, cfg, label_names),
        mode="RGB",
    ).save(save_path)
    return save_path


def restore_prediction_map(pred, coords, gt_shape, padding):
    pred_map = np.zeros(gt_shape, dtype=np.int64)
    if len(coords) == 0:
        return pred_map
    rows = coords[:, 0].astype(int) - padding
    cols = coords[:, 1].astype(int) - padding
    valid = (rows >= 0) & (rows < gt_shape[0]) & (cols >= 0) & (cols < gt_shape[1])
    pred_labels = pred.astype(np.int64) + 1
    pred_map[rows[valid], cols[valid]] = pred_labels[valid]
    return pred_map


def save_classification_visualization(
    pred_map,
    gt_map,
    label_names,
    cfg,
    title,
    filename,
    fusion_gate_map=None,
    diagnostic_label="Abundance fusion gate",
):
    masked_pred = pred_map.copy()
    masked_pred[gt_map == 0] = 0
    color_table = build_class_color_table(cfg, label_names)
    pred_image = Image.fromarray(colorize_label_map(masked_pred, cfg, label_names), mode="RGB")
    gt_image = Image.fromarray(colorize_label_map(gt_map, cfg, label_names), mode="RGB")
    width, height = pred_image.size
    gap, title_h = 24, 42
    legend_labels = sorted(set(np.unique(masked_pred)).union(set(np.unique(gt_map))) - {0})
    legend_h = max(30, 22 * len(legend_labels))
    if fusion_gate_map is None:
        canvas = Image.new("RGB", (width * 2 + gap, height + title_h + legend_h), "white")
        canvas.paste(pred_image, (0, title_h))
        canvas.paste(gt_image, (width + gap, title_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 12), title, fill=(0, 0, 0))
        draw.text((width + gap + 8, 12), "GT", fill=(0, 0, 0))
        legend_y = title_h + height + 8
    else:
        fusion_gate_map = np.asarray(fusion_gate_map, dtype=np.float32)
        if fusion_gate_map.shape != gt_map.shape:
            raise ValueError("fusion_gate_map must match the classification map shape")
        valid = np.isfinite(fusion_gate_map) & (masked_pred > 0) & (gt_map > 0)
        correct = np.full(gt_map.shape + (3,), 225, dtype=np.uint8)
        correct[valid & (masked_pred == gt_map)] = (48, 158, 91)
        correct[valid & (masked_pred != gt_map)] = (210, 62, 62)
        gate_low, gate_high = _robust_map_limits(fusion_gate_map[valid])
        clean_gate = np.nan_to_num(fusion_gate_map, nan=gate_low, posinf=gate_high, neginf=gate_low)
        gate_rgb = scalar_map_to_heatmap(clean_gate, gate_low, gate_high)
        gate_rgb[~valid] = (225, 225, 225)

        canvas = Image.new(
            "RGB",
            (width * 2 + gap, height * 2 + title_h * 2 + gap + legend_h),
            "white",
        )
        canvas.paste(pred_image, (0, title_h))
        canvas.paste(gt_image, (width + gap, title_h))
        second_y = height + title_h * 2 + gap
        canvas.paste(Image.fromarray(correct, mode="RGB"), (0, second_y))
        canvas.paste(Image.fromarray(gate_rgb, mode="RGB"), (width + gap, second_y))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 12), title, fill=(0, 0, 0))
        draw.text((width + gap + 8, 12), "Ground truth", fill=(0, 0, 0))
        draw.text((8, height + title_h + gap + 12), "Correctness: green correct / red error", fill=(0, 0, 0))
        gate_values = fusion_gate_map[valid]
        gate_stats = "no evaluated pixels"
        if gate_values.size:
            gate_stats = (
                f"p02 {gate_low:.4f}, mean {gate_values.mean():.4f}, p98 {gate_high:.4f}"
            )
        draw.text(
            (width + gap + 8, height + title_h + gap + 12),
            diagnostic_label,
            fill=(0, 0, 0),
        )
        draw.text((width + gap + 8, height + title_h + gap + 26), gate_stats, fill=(70, 70, 70))
        legend_y = second_y + height + 8

    for idx, label in enumerate(legend_labels):
        y = legend_y + idx * 22
        color = tuple(color_table[int(label)].tolist())
        draw.rectangle((8, y, 22, y + 14), fill=color)
        draw.text((30, y - 1), f"{int(label)} {label_names.get(int(label), '')}", fill=(0, 0, 0))

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    canvas.save(save_path)
    return save_path


def save_tsne_visualization(points, labels, label_names, cfg, title, filename):
    points = np.asarray(points, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected t-SNE points shape N x 2, got {points.shape}")
    if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
        raise ValueError(f"Expected labels shape N, got {labels.shape} for {points.shape[0]} points")

    width = int(cfg.get("visualization", {}).get("tsne_width", 900))
    height = int(cfg.get("visualization", {}).get("tsne_height", 720))
    margin_left = 64
    margin_top = 54
    margin_right = 220
    margin_bottom = 58
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    left, top = margin_left, margin_top
    right, bottom = width - margin_right, height - margin_bottom
    if right <= left or bottom <= top:
        raise ValueError(f"t-SNE plot size is too small: {width}x{height}")

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    labels = labels[valid]
    if points.shape[0] == 0:
        raise ValueError("No finite t-SNE points to visualize")

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    pad_x = 0.04 * (x_max - x_min)
    pad_y = 0.04 * (y_max - y_min)
    x_min -= pad_x
    x_max += pad_x
    y_min -= pad_y
    y_max += pad_y

    draw.rectangle((left, top, right, bottom), outline=(100, 100, 100))
    for ratio in [0.25, 0.5, 0.75]:
        x = left + int(round((right - left) * ratio))
        y = top + int(round((bottom - top) * ratio))
        draw.line((x, top, x, bottom), fill=(230, 230, 230))
        draw.line((left, y, right, y), fill=(230, 230, 230))

    color_table = build_class_color_table(cfg, label_names)
    xs = left + (points[:, 0] - x_min) / (x_max - x_min) * (right - left)
    ys = bottom - (points[:, 1] - y_min) / (y_max - y_min) * (bottom - top)
    radius = int(cfg.get("visualization", {}).get("tsne_point_radius", 3))
    for cls in sorted(np.unique(labels)):
        cls = int(cls)
        mask = labels == cls
        label_id = cls + 1
        if label_id < len(color_table):
            color = tuple(color_table[label_id].tolist())
        else:
            color = tuple(DEFAULT_CLASS_COLORS[1 + (cls % (len(DEFAULT_CLASS_COLORS) - 1))].tolist())
        for x, y in zip(xs[mask], ys[mask]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=color)

    draw.text((left, 18), title, fill=(0, 0, 0))
    draw.text((left, bottom + 22), "t-SNE dimension 1", fill=(0, 0, 0))
    draw.text((8, top), "t-SNE dimension 2", fill=(0, 0, 0))
    legend_x = right + 20
    legend_y = top
    for idx, cls in enumerate(sorted(np.unique(labels))):
        cls = int(cls)
        label_id = cls + 1
        color = tuple(color_table[label_id].tolist()) if label_id < len(color_table) else tuple(
            DEFAULT_CLASS_COLORS[1 + (cls % (len(DEFAULT_CLASS_COLORS) - 1))].tolist()
        )
        y = legend_y + idx * 24
        draw.rectangle((legend_x, y + 3, legend_x + 14, y + 17), fill=color)
        draw.text((legend_x + 22, y), f"{label_id} {label_names.get(label_id, '')}", fill=(0, 0, 0))

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    canvas.save(save_path)
    return save_path


def _draw_tsne_marker(draw, x, y, color, label, size):
    x = int(round(x))
    y = int(round(y))
    points = [
        (x, y - size),
        (x + size * 0.35, y - size * 0.35),
        (x + size, y),
        (x + size * 0.35, y + size * 0.35),
        (x, y + size),
        (x - size * 0.35, y + size * 0.35),
        (x - size, y),
        (x - size * 0.35, y - size * 0.35),
    ]
    draw.polygon(points, fill=color, outline=(0, 0, 0))
    draw.text((x + size + 3, y - size - 2), label, fill=(0, 0, 0))


def _draw_tsne_panel(draw, box, points, labels, color_table, label_names, panel_title, radius, markers=None):
    left, top, right, bottom = box
    points = np.asarray(points, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected t-SNE points shape N x 2, got {points.shape}")
    if labels.ndim != 1 or labels.shape[0] != points.shape[0]:
        raise ValueError(f"Expected labels shape N, got {labels.shape} for {points.shape[0]} points")

    highlight_mask = np.zeros(points.shape[0], dtype=bool)
    if markers is not None and "highlight_mask" in markers:
        highlight_mask = np.asarray(markers["highlight_mask"], dtype=bool)
        if highlight_mask.ndim != 1 or highlight_mask.shape[0] != points.shape[0]:
            raise ValueError(
                f"Expected highlight mask N, got {highlight_mask.shape} for {points.shape[0]} points"
            )

    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    labels = labels[valid]
    highlight_mask = highlight_mask[valid]
    if points.shape[0] == 0:
        raise ValueError(f"No finite t-SNE points to visualize for {panel_title}")

    marker_points = np.empty((0, 2), dtype=np.float32)
    marker_labels = np.empty((0,), dtype=np.int64)
    if markers is not None:
        marker_points = np.asarray(markers.get("points", []), dtype=np.float32)
        marker_labels = np.asarray(markers.get("labels", []), dtype=np.int64)
        if marker_points.size > 0:
            if marker_points.ndim != 2 or marker_points.shape[1] != 2:
                raise ValueError(f"Expected marker points shape N x 2, got {marker_points.shape}")
            if marker_labels.ndim != 1 or marker_labels.shape[0] != marker_points.shape[0]:
                raise ValueError(f"Expected marker labels shape N, got {marker_labels.shape} for {marker_points.shape[0]} markers")
            valid_markers = np.isfinite(marker_points).all(axis=1)
            marker_points = marker_points[valid_markers]
            marker_labels = marker_labels[valid_markers]
        else:
            marker_points = np.empty((0, 2), dtype=np.float32)
            marker_labels = np.empty((0,), dtype=np.int64)

    bounds_points = np.vstack([points, marker_points]) if marker_points.shape[0] > 0 else points
    x_min, y_min = bounds_points.min(axis=0)
    x_max, y_max = bounds_points.max(axis=0)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    pad_x = 0.04 * (x_max - x_min)
    pad_y = 0.04 * (y_max - y_min)
    x_min -= pad_x
    x_max += pad_x
    y_min -= pad_y
    y_max += pad_y

    draw.text((left, top - 24), panel_title, fill=(0, 0, 0))
    draw.rectangle((left, top, right, bottom), outline=(100, 100, 100))
    for ratio in [0.25, 0.5, 0.75]:
        x = left + int(round((right - left) * ratio))
        y = top + int(round((bottom - top) * ratio))
        draw.line((x, top, x, bottom), fill=(230, 230, 230))
        draw.line((left, y, right, y), fill=(230, 230, 230))

    xs = left + (points[:, 0] - x_min) / (x_max - x_min) * (right - left)
    ys = bottom - (points[:, 1] - y_min) / (y_max - y_min) * (bottom - top)
    for cls in sorted(np.unique(labels)):
        cls = int(cls)
        mask = labels == cls
        label_id = cls + 1
        if label_id < len(color_table):
            color = tuple(color_table[label_id].tolist())
        else:
            color = tuple(DEFAULT_CLASS_COLORS[1 + (cls % (len(DEFAULT_CLASS_COLORS) - 1))].tolist())
        for x, y in zip(xs[mask], ys[mask]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=color)

    highlight_radius = radius + 2
    for x, y in zip(xs[highlight_mask], ys[highlight_mask]):
        draw.ellipse(
            (
                x - highlight_radius,
                y - highlight_radius,
                x + highlight_radius,
                y + highlight_radius,
            ),
            outline=(0, 0, 0),
            width=2,
        )

    if markers is None:
        return
    if marker_points.shape[0] == 0:
        return

    marker_xs = left + (marker_points[:, 0] - x_min) / (x_max - x_min) * (right - left)
    marker_ys = bottom - (marker_points[:, 1] - y_min) / (y_max - y_min) * (bottom - top)
    marker_size = max(radius * 3, 8)
    for x, y, cls in zip(marker_xs, marker_ys, marker_labels):
        cls = int(cls)
        label_id = cls + 1
        if label_id < len(color_table):
            color = tuple(color_table[label_id].tolist())
        else:
            color = tuple(DEFAULT_CLASS_COLORS[1 + (cls % (len(DEFAULT_CLASS_COLORS) - 1))].tolist())
        _draw_tsne_marker(draw, float(x), float(y), color, f"P{label_id}", marker_size)


def save_multi_tsne_visualization(panels, labels, label_names, cfg, title, filename):
    labels = np.asarray(labels, dtype=np.int64)
    if len(panels) == 0:
        raise ValueError("Expected at least one t-SNE panel")

    width = int(cfg.get("visualization", {}).get("tsne_multi_width", 1500))
    height = int(cfg.get("visualization", {}).get("tsne_multi_height", 620))
    margin = 32
    title_h = 54
    legend_width = 230
    panel_gap = 24
    panel_count = len(panels)
    plot_top = margin + title_h + 28
    plot_bottom = height - 62
    plot_width = (width - margin * 2 - legend_width - panel_gap * (panel_count - 1)) // panel_count
    plot_height = plot_bottom - plot_top
    if plot_width <= 80 or plot_height <= 80:
        raise ValueError(f"t-SNE multi-panel plot size is too small: {width}x{height}")

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 22), title, fill=(0, 0, 0))

    color_table = build_class_color_table(cfg, label_names)
    radius = int(cfg.get("visualization", {}).get("tsne_point_radius", 3))
    panel_left = margin
    has_markers = False
    has_highlights = False
    for panel in panels:
        if len(panel) == 2:
            panel_title, points = panel
            markers = None
        elif len(panel) == 3:
            panel_title, points, markers = panel
            has_markers = has_markers or (
                markers is not None
                and np.asarray(markers.get("points", [])).size > 0
            )
            has_highlights = has_highlights or (
                markers is not None and bool(np.any(markers.get("highlight_mask", False)))
            )
        else:
            raise ValueError(f"Expected t-SNE panel tuple length 2 or 3, got {len(panel)}")
        box = (panel_left, plot_top, panel_left + plot_width, plot_bottom)
        _draw_tsne_panel(draw, box, points, labels, color_table, label_names, panel_title, radius, markers=markers)
        panel_left += plot_width + panel_gap

    footer = "Each subplot uses the same sampled pixels and true-label colors."
    if has_markers:
        footer += " Diamond markers P# show prototype positions."
    if has_highlights:
        footer += " Black rings mark misclassified samples."
    draw.text((margin, height - 38), footer, fill=(0, 0, 0))
    legend_x = width - legend_width + 8
    legend_y = plot_top
    draw.text((legend_x, legend_y - 28), "Classes", fill=(0, 0, 0))
    for idx, cls in enumerate(sorted(np.unique(labels))):
        cls = int(cls)
        label_id = cls + 1
        if label_id < len(color_table):
            color = tuple(color_table[label_id].tolist())
        else:
            color = tuple(DEFAULT_CLASS_COLORS[1 + (cls % (len(DEFAULT_CLASS_COLORS) - 1))].tolist())
        y = legend_y + idx * 24
        draw.rectangle((legend_x, y + 3, legend_x + 14, y + 17), fill=color)
        draw.text((legend_x + 22, y), f"{label_id} {label_names.get(label_id, '')}", fill=(0, 0, 0))

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    canvas.save(save_path)
    return save_path


def _normalize_image(image):
    image = np.asarray(image, dtype=np.float32)
    low = np.percentile(image, 1)
    high = np.percentile(image, 99)
    if high <= low:
        high = float(image.max())
        low = float(image.min())
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    image = np.clip((image - low) / (high - low), 0.0, 1.0)
    return (image * 255).astype(np.uint8)


def _normalize_rgb_channels(image, reference=None):
    image = np.asarray(image, dtype=np.float32)
    reference = image if reference is None else np.asarray(reference, dtype=np.float32)
    low = np.percentile(reference, 1, axis=(0, 1), keepdims=True)
    high = np.percentile(reference, 99, axis=(0, 1), keepdims=True)
    fallback_low = reference.min(axis=(0, 1), keepdims=True)
    fallback_high = reference.max(axis=(0, 1), keepdims=True)
    low = np.where(high > low, low, fallback_low)
    high = np.where(high > low, high, fallback_high)
    scale = np.where(high > low, high - low, 1.0)
    image = np.clip((image - low) / scale, 0.0, 1.0)
    return (image * 255).astype(np.uint8)


def _as_band_first_patch(patch):
    patch = np.asarray(patch, dtype=np.float32)
    if patch.ndim != 3:
        raise ValueError(f"Expected HSI patch shape B x H x W, got {patch.shape}")
    if patch.shape[-1] > patch.shape[0] and patch.shape[-1] > patch.shape[1]:
        patch = np.moveaxis(patch, -1, 0)
    return patch


def _resolve_rgb_bands(num_bands, selected_bands=None):
    if selected_bands is None:
        return [0, num_bands // 2, num_bands - 1] if num_bands >= 3 else list(range(num_bands))
    bands = [int(item) for item in selected_bands]
    if len(bands) != 3:
        raise ValueError(f"Expected exactly 3 RGB bands, got {bands}")
    for band in bands:
        if band < 0 or band >= num_bands:
            raise ValueError(f"RGB band {band} is out of range for {num_bands} bands")
    return bands


def hsi_patch_to_rgb(patch, selected_bands=None, reference_patch=None):
    patch = _as_band_first_patch(patch)
    reference_patch = patch if reference_patch is None else _as_band_first_patch(reference_patch)
    if patch.shape[0] != reference_patch.shape[0]:
        raise ValueError(f"Patch band count {patch.shape[0]} does not match reference {reference_patch.shape[0]}")
    bands = patch.shape[0]
    if bands >= 3:
        selected = _resolve_rgb_bands(bands, selected_bands)
        image = np.stack([patch[idx] for idx in selected], axis=-1)
        reference = np.stack([reference_patch[idx] for idx in selected], axis=-1)
        return _normalize_rgb_channels(image, reference)
    else:
        gray = patch.mean(axis=0)
        image = np.stack([gray, gray, gray], axis=-1)
    return _normalize_image(image)


def hsi_image_to_rgb(cube, selected_bands=None, reference_cube=None):
    cube = np.asarray(cube, dtype=np.float32)
    if cube.ndim != 3:
        raise ValueError(f"Expected HSI image shape H x W x B, got {cube.shape}")
    reference_cube = cube if reference_cube is None else np.asarray(reference_cube, dtype=np.float32)
    if reference_cube.shape[-1] != cube.shape[-1]:
        raise ValueError(f"Cube band count {cube.shape[-1]} does not match reference {reference_cube.shape[-1]}")
    bands = cube.shape[-1]
    if bands >= 3:
        selected = _resolve_rgb_bands(bands, selected_bands)
        image = np.stack([cube[..., idx] for idx in selected], axis=-1)
        reference = np.stack([reference_cube[..., idx] for idx in selected], axis=-1)
        return _normalize_rgb_channels(image, reference)
    gray = cube.mean(axis=-1)
    image = np.stack([gray, gray, gray], axis=-1)
    return _normalize_image(image)


def error_patch_to_rgb(error_patch):
    error = np.asarray(error_patch, dtype=np.float32)
    if error.ndim == 3:
        error = error.mean(axis=0)
    gray = _normalize_image(error)
    return np.stack([gray, gray, gray], axis=-1)


def abundance_map_to_rgb(abundance_map):
    abundance_map = np.asarray(abundance_map, dtype=np.float32)
    if abundance_map.ndim != 3:
        raise ValueError(f"Expected abundance map shape M x H x W, got {abundance_map.shape}")
    dominant = np.argmax(abundance_map, axis=0).astype(np.int64) + 1
    confidence = np.max(abundance_map, axis=0)
    color = colorize_label_map(dominant).astype(np.float32)
    confidence = np.clip(confidence, 0.0, 1.0)[..., None]
    color = 35.0 + confidence * (color - 35.0)
    return color.astype(np.uint8)


def abundance_strength_to_rgb(abundance_map):
    abundance_map = np.asarray(abundance_map, dtype=np.float32)
    if abundance_map.ndim != 3:
        raise ValueError(f"Expected abundance map shape M x H x W, got {abundance_map.shape}")
    confidence = np.max(abundance_map, axis=0)
    gray = _normalize_image(confidence)
    heatmap = np.zeros(gray.shape + (3,), dtype=np.uint8)
    value = gray.astype(np.float32) / 255.0
    heatmap[..., 0] = np.clip(3.0 * value - 1.0, 0.0, 1.0) * 255.0
    heatmap[..., 1] = np.clip(3.0 * value, 0.0, 1.0) * 255.0
    heatmap[..., 2] = np.clip(1.5 - 3.0 * value, 0.0, 1.0) * 255.0
    return heatmap.astype(np.uint8)


def scalar_map_to_heatmap(values, value_min=0.0, value_max=1.0):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected scalar map shape H x W, got {values.shape}")
    scale = max(float(value_max) - float(value_min), 1e-12)
    value = np.clip((values - float(value_min)) / scale, 0.0, 1.0)
    heatmap = np.zeros(value.shape + (3,), dtype=np.uint8)
    heatmap[..., 0] = np.clip(2.0 * value - 0.25, 0.0, 1.0) * 255.0
    heatmap[..., 1] = np.clip(1.5 - 2.0 * np.abs(value - 0.5), 0.0, 1.0) * 255.0
    heatmap[..., 2] = np.clip(1.25 - 2.0 * value, 0.0, 1.0) * 255.0
    return heatmap


def endmember_spectra_to_rgb(endmembers, width, height=None):
    endmembers = np.asarray(endmembers, dtype=np.float32)
    if endmembers.ndim != 2:
        raise ValueError(f"Expected endmember shape M x B, got {endmembers.shape}")
    height = int(width if height is None else height)
    width = int(width)
    margin_left = 46
    margin_top = 28
    margin_right = 120 if width >= 360 else 12
    margin_bottom = 36
    plot = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(plot)
    left, top = margin_left, margin_top
    right, bottom = width - margin_right, height - margin_bottom
    if right <= left or bottom <= top:
        raise ValueError(f"Endmember plot size is too small: {width}x{height}")

    spectra = np.asarray(endmembers, dtype=np.float32)
    finite = spectra[np.isfinite(spectra)]
    if finite.size == 0:
        spectra = np.zeros_like(spectra)
        y_min, y_max = 0.0, 1.0
    else:
        y_min = float(finite.min())
        y_max = float(finite.max())
        if y_max <= y_min:
            y_max = y_min + 1.0
    padding = 0.05 * (y_max - y_min)
    y_min -= padding
    y_max += padding

    draw.rectangle((left, top, right, bottom), outline=(120, 120, 120))
    for ratio in [0.25, 0.5, 0.75]:
        y = top + int(round((bottom - top) * ratio))
        draw.line((left, y, right, y), fill=(225, 225, 225))
    draw.line((left, bottom, right, bottom), fill=(80, 80, 80))
    draw.line((left, top, left, bottom), fill=(80, 80, 80))

    if spectra.shape[1] == 1:
        xs = np.array([(left + right) / 2.0], dtype=np.float32)
    else:
        xs = np.linspace(left, right, spectra.shape[1], dtype=np.float32)
    for idx, spectrum in enumerate(spectra):
        color_idx = 1 + (idx % (len(DEFAULT_CLASS_COLORS) - 1))
        color = tuple(DEFAULT_CLASS_COLORS[color_idx].tolist())
        ys = bottom - ((spectrum - y_min) / (y_max - y_min)) * (bottom - top)
        ys = np.clip(ys, top, bottom)
        points = [(float(x), float(y)) for x, y in zip(xs, ys)]
        if len(points) == 1:
            x0, y0 = points[0]
            draw.ellipse((x0 - 2, y0 - 2, x0 + 2, y0 + 2), fill=color)
        else:
            draw.line(points, fill=color, width=2)

        if width >= 360:
            legend_x = right + 12
            legend_y = top + idx * 16
            draw.line((legend_x, legend_y + 6, legend_x + 18, legend_y + 6), fill=color, width=2)
            draw.text((legend_x + 24, legend_y), f"E{idx + 1:02d}", fill=(0, 0, 0))

    draw.text((left, 8), f"Endmember spectra (M={spectra.shape[0]}, B={spectra.shape[1]})", fill=(0, 0, 0))
    draw.text((left, bottom + 12), "Band index", fill=(0, 0, 0))
    draw.text((4, top), f"{y_max:.3f}", fill=(0, 0, 0))
    draw.text((4, bottom - 10), f"{y_min:.3f}", fill=(0, 0, 0))
    return np.asarray(plot, dtype=np.uint8)


def _resize_nearest(image, size):
    resampling = getattr(Image, "Resampling", Image).NEAREST
    return image.resize((size, size), resampling)


def save_hapke_reconstruction_visualization(
    x,
    x_hat,
    abundance_map,
    endmembers,
    cfg,
    filename,
    title="Stage A Hapke physical outputs",
):
    selected_bands = cfg.get("visualization", {}).get("hsi_rgb_bands")
    original = hsi_patch_to_rgb(x, selected_bands=selected_bands)
    reconstructed = hsi_patch_to_rgb(x_hat, selected_bands=selected_bands, reference_patch=x)
    abundance = abundance_map_to_rgb(abundance_map)

    panel_size = int(cfg.get("visualization", {}).get("hapke_panel_size", 160))
    endmember_width = int(cfg.get("visualization", {}).get("endmember_plot_width", max(420, panel_size * 2)))
    endmember_height = int(cfg.get("visualization", {}).get("endmember_plot_height", 260))
    endmember_plot = endmember_spectra_to_rgb(endmembers, endmember_width, endmember_height)
    gap, margin, title_h, label_h = 20, 18, 42, 30
    width = margin * 2 + max(panel_size * 3 + gap * 2, endmember_width)
    height = margin + title_h + panel_size + label_h + gap + endmember_height + margin
    canvas = Image.new("RGB", (width, height), "white")
    images = [
        (Image.fromarray(original, mode="RGB"), "Original"),
        (Image.fromarray(reconstructed, mode="RGB"), "Hapke recon"),
        (Image.fromarray(abundance, mode="RGB"), "Abundance map"),
    ]
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, margin), title, fill=(0, 0, 0))
    for idx, (image, label) in enumerate(images):
        x0 = margin + idx * (panel_size + gap)
        y0 = margin + title_h
        resized = _resize_nearest(image, panel_size)
        canvas.paste(resized, (x0, y0))
        draw.rectangle((x0, y0, x0 + panel_size - 1, y0 + panel_size - 1), outline=(180, 180, 180))
        draw.text((x0, y0 + panel_size + 8), label, fill=(0, 0, 0))
    canvas.paste(Image.fromarray(endmember_plot, mode="RGB"), (margin, margin + title_h + panel_size + label_h + gap))

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    canvas.save(save_path)
    return save_path


def _fit_to_panel(image, panel_size):
    width, height = image.size
    scale = min(panel_size / width, panel_size / height)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resampling = getattr(Image, "Resampling", Image).NEAREST
    return image.resize(new_size, resampling)


def _robust_map_limits(values, lower_percentile=2.0, upper_percentile=98.0):
    finite = np.asarray(values, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, [lower_percentile, upper_percentile])
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def spearman_correlation(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float("nan")

    def rank(values):
        order = np.argsort(values, kind="mergesort")
        ranked = np.empty(values.size, dtype=np.float64)
        sorted_values = values[order]
        start = 0
        while start < values.size:
            end = start + 1
            while end < values.size and sorted_values[end] == sorted_values[start]:
                end += 1
            ranked[order[start:end]] = 0.5 * (start + end - 1)
            start = end
        return ranked

    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def save_abundance_uncertainty_visualization(
    uncertainty,
    mixedness,
    abundance_mean,
    reconstruction_error,
    cfg,
    filename,
    title="Stage A probabilistic abundance diagnostics",
    concentration=None,
    posterior_variance=None,
    reconstruction_rmse=None,
):
    uncertainty = np.asarray(uncertainty, dtype=np.float32)
    mixedness = np.asarray(mixedness, dtype=np.float32)
    abundance_mean = np.asarray(abundance_mean, dtype=np.float32)
    reconstruction_sam = np.asarray(reconstruction_error, dtype=np.float32)
    if uncertainty.ndim != 2 or mixedness.shape != uncertainty.shape:
        raise ValueError("Uncertainty and mixedness must have the same H x W shape")
    if abundance_mean.ndim != 3 or abundance_mean.shape[1:] != uncertainty.shape:
        raise ValueError("abundance_mean must have shape M x H x W matching the diagnostic maps")
    if reconstruction_sam.shape != uncertainty.shape:
        raise ValueError("reconstruction_error must have the same H x W shape as uncertainty")

    kappa_reference = float(
        cfg.get("probabilistic_abundance", {}).get("kappa_target", 10.0)
    )
    if concentration is None:
        concentration = kappa_reference * (1.0 - uncertainty) / np.clip(
            uncertainty,
            1e-8,
            None,
        )
    concentration = np.asarray(concentration, dtype=np.float32)
    if concentration.shape != uncertainty.shape:
        raise ValueError("concentration must have the same H x W shape as uncertainty")

    if posterior_variance is None:
        component_variance = (
            abundance_mean * (1.0 - abundance_mean)
            / (concentration[None, ...] + 1.0)
        )
        posterior_variance = component_variance.mean(axis=0)
    posterior_variance = np.asarray(posterior_variance, dtype=np.float32)
    if posterior_variance.shape != uncertainty.shape:
        raise ValueError("posterior_variance must have the same H x W shape as uncertainty")

    if reconstruction_rmse is None:
        reconstruction_rmse = np.full_like(uncertainty, np.nan)
    reconstruction_rmse = np.asarray(reconstruction_rmse, dtype=np.float32)
    if reconstruction_rmse.shape != uncertainty.shape:
        raise ValueError("reconstruction_rmse must have the same H x W shape as uncertainty")

    dominant = np.argmax(abundance_mean, axis=0).astype(np.int64) + 1
    max_abundance = np.max(abundance_mean, axis=0)
    spatial_maps = [
        ("Maximum abundance", max_abundance),
        ("Normalized mixedness", mixedness),
        ("Reconstruction RMSE", reconstruction_rmse),
        ("Dirichlet concentration (kappa)", concentration),
        ("Dirichlet uncertainty (u)", uncertainty),
        ("Mean posterior variance", posterior_variance),
        ("Spectral angle (rad)", reconstruction_sam),
    ]
    panel_size = int(cfg.get("visualization", {}).get("uncertainty_panel_size", 210))
    gap, margin, title_h, section_h, cell_extra = 20, 24, 70, 24, 62
    cell_h = panel_size + cell_extra
    width = margin * 2 + 4 * panel_size + 3 * gap
    explanation_h = 126
    height = margin + title_h + 2 * (section_h + cell_h) + gap + explanation_h + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = {
        "title": _plot_font(24, bold=True),
        "subtitle": _plot_font(13),
        "section": _plot_font(13, bold=True),
        "label": _plot_font(14, bold=True),
        "small": _plot_font(11),
        "note": _plot_font(12),
        "note_bold": _plot_font(12, bold=True),
    }
    dataset_name = str(cfg.get("dataset", {}).get("name", "Dataset"))
    draw.text((margin, margin), f"{dataset_name} | {title}", fill=(20, 27, 38), font=fonts["title"])
    draw.text(
        (margin, margin + 36),
        "Posterior-mean composition, posterior spread, and reconstruction fit are shown as separate diagnostics.",
        fill=(76, 86, 99),
        font=fonts["subtitle"],
    )

    first_row_y = margin + title_h
    second_row_y = first_row_y + section_h + cell_h + gap
    draw.text((margin, first_row_y), "A. Posterior mean composition and spatial fit", fill=(36, 86, 139), font=fonts["section"])
    draw.text((margin, second_row_y), "B. Posterior precision, spread, and spectral fit", fill=(167, 84, 33), font=fonts["section"])

    panel_positions = []
    for index in range(8):
        row, col = divmod(index, 4)
        row_y = first_row_y if row == 0 else second_row_y
        panel_positions.append((margin + col * (panel_size + gap), row_y + section_h))

    endmembers = cfg.get("endmember_library", {}).get("endmembers", [])
    endmember_names = {
        index + 1: str(item.get("label", f"E{index + 1:02d}"))
        for index, item in enumerate(endmembers)
    }
    dominant_image = Image.fromarray(
        colorize_label_map(dominant, cfg=cfg, label_names=endmember_names),
        mode="RGB",
    )
    fitted = _fit_to_panel(dominant_image, panel_size)
    dominant_x, dominant_y = panel_positions[0]
    canvas.paste(
        fitted,
        (
            dominant_x + (panel_size - fitted.size[0]) // 2,
            dominant_y + (panel_size - fitted.size[1]) // 2,
        ),
    )
    draw.rectangle(
        (dominant_x, dominant_y, dominant_x + panel_size - 1, dominant_y + panel_size - 1),
        outline=(185, 191, 200),
    )
    draw.text(
        (dominant_x, dominant_y + panel_size + 7),
        "Dominant endmember",
        fill=(20, 27, 38),
        font=fonts["label"],
    )
    values, counts = np.unique(dominant, return_counts=True)
    order = np.argsort(counts)[::-1][:2]
    dominant_summary = " | ".join(
        f"E{int(values[idx]):02d} {100.0 * counts[idx] / dominant.size:.1f}%"
        for idx in order
    )
    draw.text(
        (dominant_x, dominant_y + panel_size + 31),
        dominant_summary,
        fill=(70, 78, 90),
        font=fonts["small"],
    )
    if len(order) == 1:
        label = endmember_names.get(int(values[order[0]]), "")
        draw.text(
            (dominant_x, dominant_y + panel_size + 47),
            label,
            fill=(70, 78, 90),
            font=fonts["small"],
        )

    for idx, (label, values) in enumerate(spatial_maps):
        x0, y0 = panel_positions[idx + 1]
        value_min, value_max = _robust_map_limits(values)
        clean_values = np.nan_to_num(values, nan=value_min, posinf=value_max, neginf=value_min)
        image = Image.fromarray(scalar_map_to_heatmap(clean_values, value_min, value_max), mode="RGB")
        fitted = _fit_to_panel(image, panel_size)
        paste_x = x0 + (panel_size - fitted.size[0]) // 2
        paste_y = y0 + (panel_size - fitted.size[1]) // 2
        canvas.paste(fitted, (paste_x, paste_y))
        draw.rectangle((x0, y0, x0 + panel_size - 1, y0 + panel_size - 1), outline=(185, 191, 200))
        draw.text((x0, y0 + panel_size + 7), label, fill=(20, 27, 38), font=fonts["label"])
        draw.text(
            (x0, y0 + panel_size + 29),
            f"p02 {value_min:.4g}  median {np.nanmedian(values):.4g}",
            fill=(70, 78, 90),
            font=fonts["small"],
        )
        draw.text(
            (x0, y0 + panel_size + 43),
            f"p98 {value_max:.4g}",
            fill=(70, 78, 90),
            font=fonts["small"],
        )

    note_top = second_row_y + section_h + cell_h + gap
    draw.rounded_rectangle(
        (margin, note_top, width - margin, note_top + explanation_h),
        radius=8,
        fill=(246, 248, 251),
        outline=(210, 216, 224),
    )
    draw.text((margin + 16, note_top + 13), "How to read this figure", fill=(20, 27, 38), font=fonts["note_bold"])
    note_lines = [
        "Mean composition: dominant / maximum / mixedness describe composition. Mixedness is not uncertainty.",
        f"Posterior spread: kappa is concentration; u = {kappa_reference:g} / (kappa + {kappa_reference:g}); variance is mean component variance.",
        "RMSE and spectral angle assess reconstruction only. They do not calibrate Dirichlet uncertainty.",
        "Stage B uses semantic discriminability and a residual gate; Dirichlet reliability is diagnostic only.",
    ]
    for line_index, line in enumerate(note_lines):
        draw.text(
            (margin + 16, note_top + 37 + 20 * line_index),
            line,
            fill=(65, 74, 87),
            font=fonts["note"],
        )
    save_path = Path(cfg["result_dirs"]["png"]) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)
    return save_path


def save_stage_b_diagnostics_visualization(
    diagnostic_maps,
    cfg,
    filename,
    title="Stage B diagnostics",
):
    panel_specs = [
        ("abundance_discriminability", "Abundance discriminability", 0.0, 1.0),
        ("abundance_teacher_margin", "Abundance top-2 margin", 0.0, 1.0),
        ("abundance_teacher_correct", "Abundance teacher correct", 0.0, 1.0),
        ("relation_kl", "Abundance-to-visual KL", None, None),
        (
            "abundance_gate",
            "Residual abundance gate",
            1.0 - float(cfg.get("model", {}).get("abundance_gate_strength", 0.5)),
            1.0,
        ),
        ("classification_margin", "Final cosine margin", None, None),
    ]
    arrays = {}
    reference_shape = None
    for key, _, _, _ in panel_specs:
        if key not in diagnostic_maps:
            raise ValueError(f"Missing Stage B diagnostic map: {key}")
        values = np.asarray(diagnostic_maps[key], dtype=np.float32)
        if values.ndim != 2:
            raise ValueError(f"Stage B diagnostic map {key} must be H x W, got {values.shape}")
        if reference_shape is None:
            reference_shape = values.shape
        elif values.shape != reference_shape:
            raise ValueError("All Stage B diagnostic maps must have the same H x W shape")
        arrays[key] = values

    panel_size = int(cfg.get("visualization", {}).get("stage_b_panel_size", 220))
    gap, margin, title_h, section_h, cell_extra = 22, 24, 70, 24, 62
    cell_h = panel_size + cell_extra
    note_h = 92
    width = margin * 2 + 3 * panel_size + 2 * gap
    height = margin + title_h + 2 * (section_h + cell_h) + gap + note_h + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = {
        "title": _plot_font(23, bold=True),
        "subtitle": _plot_font(13),
        "section": _plot_font(13, bold=True),
        "label": _plot_font(14, bold=True),
        "small": _plot_font(11),
        "note": _plot_font(12),
        "note_bold": _plot_font(12, bold=True),
    }
    dataset_name = str(cfg.get("dataset", {}).get("name", "Dataset"))
    draw.text((margin, margin), f"{dataset_name} | {title}", fill=(20, 27, 38), font=fonts["title"])
    draw.text(
        (margin, margin + 35),
        "Class discriminability, teacher correctness, relation transfer, and the final decision margin are evaluated separately.",
        fill=(76, 86, 99),
        font=fonts["subtitle"],
    )

    first_row_y = margin + title_h
    second_row_y = first_row_y + section_h + cell_h + gap
    draw.text((margin, first_row_y), "A. Is abundance class-discriminative and correct?", fill=(36, 86, 139), font=fonts["section"])
    draw.text((margin, second_row_y), "B. How strongly does abundance affect the visual classifier?", fill=(167, 84, 33), font=fonts["section"])

    for index, (key, label, fixed_min, fixed_max) in enumerate(panel_specs):
        row, col = divmod(index, 3)
        row_y = first_row_y if row == 0 else second_row_y
        x0 = margin + col * (panel_size + gap)
        y0 = row_y + section_h
        values = arrays[key]
        valid = np.isfinite(values)
        if fixed_min is None or fixed_max is None:
            value_min, value_max = _robust_map_limits(values)
        else:
            value_min, value_max = float(fixed_min), float(fixed_max)
        clean = np.nan_to_num(values, nan=value_min, posinf=value_max, neginf=value_min)
        heatmap = scalar_map_to_heatmap(clean, value_min, value_max)
        heatmap[~valid] = np.array([238, 241, 245], dtype=np.uint8)
        fitted = _fit_to_panel(Image.fromarray(heatmap, mode="RGB"), panel_size)
        canvas.paste(
            fitted,
            (
                x0 + (panel_size - fitted.size[0]) // 2,
                y0 + (panel_size - fitted.size[1]) // 2,
            ),
        )
        draw.rectangle((x0, y0, x0 + panel_size - 1, y0 + panel_size - 1), outline=(185, 191, 200))
        draw.text((x0, y0 + panel_size + 7), label, fill=(20, 27, 38), font=fonts["label"])
        finite = values[valid]
        if key == "abundance_teacher_correct":
            stats = f"accuracy {100.0 * float(finite.mean()):.2f}%" if finite.size else "accuracy n/a"
            draw.text((x0, y0 + panel_size + 31), stats, fill=(70, 78, 90), font=fonts["small"])
        elif finite.size:
            p02, median, p98 = np.percentile(finite, [2, 50, 98])
            draw.text(
                (x0, y0 + panel_size + 29),
                f"p02 {p02:.4g}  median {median:.4g}",
                fill=(70, 78, 90),
                font=fonts["small"],
            )
            draw.text((x0, y0 + panel_size + 45), f"p98 {p98:.4g}", fill=(70, 78, 90), font=fonts["small"])

    note_top = second_row_y + section_h + cell_h + gap
    draw.rounded_rectangle(
        (margin, note_top, width - margin, note_top + note_h),
        radius=8,
        fill=(246, 248, 251),
        outline=(210, 216, 224),
    )
    draw.text((margin + 16, note_top + 13), "Interpretation", fill=(20, 27, 38), font=fonts["note_bold"])
    draw.text(
        (margin + 16, note_top + 37),
        "High discriminability helps only when the abundance teacher is correct; correctness exposes confident mistakes.",
        fill=(65, 74, 87),
        font=fonts["note"],
    )
    draw.text(
        (margin + 16, note_top + 59),
        "The gate is derived from discriminability. Lower relation KL is better only when the teacher is valid.",
        fill=(65, 74, 87),
        font=fonts["note"],
    )

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)
    return save_path


def save_hapke_full_unmixing_visualization(
    x,
    x_hat,
    abundance_map,
    endmembers,
    cfg,
    filename,
    title="Stage A Hapke 64x64 unmixing",
):
    selected_bands = cfg.get("visualization", {}).get("hsi_rgb_bands")
    original = hsi_image_to_rgb(x, selected_bands=selected_bands)
    reconstructed = hsi_image_to_rgb(x_hat, selected_bands=selected_bands, reference_cube=x)
    abundance_map = np.asarray(abundance_map, dtype=np.float32)
    if abundance_map.ndim != 3:
        raise ValueError(f"Expected abundance map shape M x H x W, got {abundance_map.shape}")
    abundance = abundance_strength_to_rgb(abundance_map)

    panel_size = int(cfg.get("visualization", {}).get("full_unmix_panel_size", 96))
    endmember_width = int(cfg.get("visualization", {}).get("endmember_plot_width", 520))
    endmember_height = int(cfg.get("visualization", {}).get("endmember_plot_height", 280))
    endmember_plot = endmember_spectra_to_rgb(endmembers, endmember_width, endmember_height)
    panels = [
        (Image.fromarray(original, mode="RGB"), "Origin"),
        (Image.fromarray(reconstructed, mode="RGB"), "Recon"),
        (Image.fromarray(abundance, mode="RGB"), "Abundance"),
    ]

    gap, margin, title_h, label_h = 20, 18, 34, 22
    cols = 3
    width = margin * 2 + max(cols * panel_size + (cols - 1) * gap, endmember_width)
    height = margin + title_h + panel_size + label_h + gap + endmember_height + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, margin), title, fill=(0, 0, 0))

    for idx, (image, label) in enumerate(panels):
        x0 = margin + idx * (panel_size + gap)
        y0 = margin + title_h
        fitted = _fit_to_panel(image, panel_size)
        paste_x = x0 + (panel_size - fitted.size[0]) // 2
        paste_y = y0 + (panel_size - fitted.size[1]) // 2
        canvas.paste(fitted, (paste_x, paste_y))
        draw.rectangle((x0, y0, x0 + panel_size - 1, y0 + panel_size - 1), outline=(180, 180, 180))
        if label:
            draw.text((x0, y0 + panel_size + 8), label, fill=(0, 0, 0))
    canvas.paste(Image.fromarray(endmember_plot, mode="RGB"), (margin, margin + title_h + panel_size + label_h + gap))

    save_path = Path(cfg["result_dirs"]["png"]) / filename
    canvas.save(save_path)
    return save_path




def confusion_matrix(target, pred, labels):
    label_to_index = {int(label): idx for idx, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(target, pred):
        if int(t) in label_to_index and int(p) in label_to_index:
            matrix[label_to_index[int(t)], label_to_index[int(p)]] += 1
    return matrix


def compute_sample_metrics(pred, target, class_names):
    pred = np.asarray(pred, dtype=np.int64)
    target = np.asarray(target, dtype=np.int64)
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(target, pred, labels)
    per_class = []
    for idx, name in enumerate(class_names):
        total = int(matrix[idx, :].sum())
        correct = int(matrix[idx, idx])
        accuracy = correct / total * 100.0 if total > 0 else 0.0
        per_class.append({
            "label": idx + 1,
            "name": name,
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
        })
    total = matrix.sum()
    oa = float(np.trace(matrix) / total * 100.0) if total > 0 else 0.0
    aa = float(np.mean([item["accuracy"] for item in per_class])) if per_class else 0.0
    po = np.trace(matrix) / total if total > 0 else 0.0
    pe = (matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / (total * total) if total > 0 else 0.0
    kappa = float((po - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else 0.0
    return oa, aa, kappa, per_class, matrix


def compute_map_metrics(pred_map, gt_map, class_names):
    mask = gt_map > 0
    pred = pred_map[mask].astype(np.int64)
    target = gt_map[mask].astype(np.int64)
    labels = list(range(1, len(class_names) + 1))
    matrix = confusion_matrix(target, pred, labels)
    per_class = []
    for idx, label in enumerate(labels):
        total = int(matrix[idx, :].sum())
        correct = int(matrix[idx, idx])
        accuracy = correct / total * 100.0 if total > 0 else 0.0
        per_class.append({
            "label": label,
            "name": class_names[idx],
            "total": total,
            "correct": correct,
            "accuracy": accuracy,
        })
    oa = float((pred == target).sum() / len(target) * 100.0) if len(target) else 0.0
    aa = float(np.mean([item["accuracy"] for item in per_class])) if per_class else 0.0
    total = matrix.sum()
    po = np.trace(matrix) / total if total > 0 else 0.0
    pe = (matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / (total * total) if total > 0 else 0.0
    kappa = float((po - pe) / (1.0 - pe)) if abs(1.0 - pe) > 1e-12 else 0.0
    return oa, aa, kappa, per_class, matrix


def save_metrics_txt(oa, aa, kappa, per_class, matrix, cfg, checkpoint_path, filename):
    save_path = Path(cfg["result_dirs"]["txt"]) / filename
    with save_path.open("w", encoding="utf-8") as handle:
        handle.write(f"checkpoint\t{checkpoint_path}\n")
        handle.write(f"OA\t{oa:.6f}\n")
        handle.write(f"AA\t{aa:.6f}\n")
        handle.write(f"kappa\t{kappa:.6f}\n\n")
        handle.write("per_class_accuracy\n")
        handle.write("label\tclass\ttotal\tcorrect\taccuracy\n")
        for item in per_class:
            handle.write(
                f"{item['label']}\t{item['name']}\t{item['total']}\t"
                f"{item['correct']}\t{item['accuracy']:.6f}\n"
            )
        handle.write("\nconfusion_matrix_rows_gt_cols_pred\n")
        handle.write("\t" + "\t".join(str(item["label"]) for item in per_class) + "\n")
        for item, row in zip(per_class, matrix):
            handle.write(str(item["label"]) + "\t" + "\t".join(str(int(value)) for value in row) + "\n")
    return save_path
