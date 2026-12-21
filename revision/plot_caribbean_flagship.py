#!/usr/bin/env python3
"""Plot Figure 3 from local design results and Natural Earth coastline."""
import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASEMAP_BOUNDS = (-83.4, 16.7, -73.3, 29.7)
BASEMAP_SHA256 = "0b8e670cf80dce9cbebe2a193bc44ba5602758c22e1fa603980553646d7ff162"
RESULTS = "results/hurdat_v3_decision_summary.json"

def _clip_ordinates(points, axis, bound, side):
    if not points:
        return []
    last = points[-1]
    clipped = []
    for point in points:
        old_in = side * (last[axis] - bound) >= 0
        new_in = side * (point[axis] - bound) >= 0
        if new_in != old_in:
            idx = 1-axis
            u = (bound - last[axis]) / (point[axis] - last[axis])
            intersection = last[idx] + u*(point[idx] - last[idx])
            clipped.append((bound, intersection) if axis == 0 else (intersection, bound))
        if new_in:
            clipped.append(point)
        last = point
    return clipped

def extract_land_polygons(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASEMAP_SHA256:
        raise ValueError("Unexpected Natural Earth land archive SHA-256")
    with zipfile.ZipFile(source) as folder:
        shapefile = folder.read("ne_50m_land.shp")
    rings = []
    xmin, ymin, xmax, ymax = BASEMAP_BOUNDS
    offset = 100
    while offset < len(shapefile):
        _, length_16bit = struct.unpack_from(">2i", shapefile, offset)
        start = offset + 8
        offset = start + length_16bit * 2
        shape_type, = struct.unpack_from("<i", shapefile, start)
        if shape_type == 0:
            continue
        if shape_type != 5:
            raise ValueError(f"Unexpected format: shape type {shape_type}")
        l, b, r, t, n_parts, n_pts = struct.unpack_from("<4d2i", shapefile, start + 4)
        if r < xmin or l > xmax or t < ymin or b > ymax:
            continue
        part_starts = struct.unpack_from(f"<{n_parts}i", shapefile, start + 44) + (n_pts,)
        pts = list(struct.iter_unpack("<2d", shapefile[start + 44 + 4*n_parts:offset]))
        for i,j in zip(part_starts, part_starts[1:]):
            ring = pts[i:j]
            if ring[-1] == ring[0]:
                ring = ring[:-1]
            for a,x,sign in [(0,xmin,1),(1,ymin,1),(0,xmax,-1),(1,ymax,-1)]:
                ring = _clip_ordinates(ring,a,x,sign)
            if len(ring) >= 3:
                rings.append([[round(x,5),round(y,5)] for x,y in ring])
    if not rings:
        raise ValueError("No land rings after clipping")
    return {"source": "Natural Earth 1:50m Land, version 4.1.0, public domain",
            "source_archive_sha256": BASEMAP_SHA256, "clip_bounds": BASEMAP_BOUNDS, "rings": rings}

def choices(scores):
    """Read the fixed designs and their joint-model outage probabilities."""
    groups = {"Bahamas": set(), "Jamaica": set()}
    for row in scores["comparisons"]:
        for design in row["selected"].values():
            groups["Bahamas"].update(design["source_landings"])
            groups["Jamaica"].update(design["target_landings"])
    if [len(g) for g in groups.values()] != [5, 3]:
        raise ValueError("Check the list of eligible sites against Section 5.2")
    row, = (r for r in scores["comparisons"]
            if r["threshold_kt"] == 34 and r["background"] == "nominal")
    designs = [row["selected"][m] for m in ("joint", "independent_weather")]
    chosen = [set(d["source_landings"] + d["target_landings"]) for d in designs]
    if any(len(s & region) != 2 for s in chosen for region in groups.values()):
        raise ValueError("Each design must select two sites per region")
    values = [[100 * d[k + "_joint_U"] for d in designs] for k in ("train", "heldout")]
    periods = []
    for split in ("train", "heldout"):
        years = scores[split + "_years"]
        periods.append(f"{years[0]}–{years[-1]}")
    return groups, chosen, values, periods


def figure(scores, land, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    groups, chosen, values, periods = choices(scores)
    ink, blue, rust = "#192f40", "#175e88", "#ac4916"
    rule, gray = "#bed0d6", "#475d66"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "text.color": ink, "xtick.color": gray, "ytick.color": gray,
                         "pdf.fonttype": 42, "hatch.linewidth": .65})
    fig = plt.figure(figsize=(7.85, 3.55), facecolor="white")
    loc = fig.add_axes((.063, .224, .242, .667))
    sites = fig.add_axes((.34, .224, .295, .667))
    bars = fig.add_axes((.718, .224, .275, .667))
    for ax, title in zip((loc, sites, bars),
                         ("(a) Study regions", "(b) Selected sites", "(c) Joint-model outage")):
        ax.set_title(title, fontsize=10.4, fontweight="bold", loc="left", pad=7)

    loc.set_facecolor("#eef6fa")
    loc.add_collection(PolyCollection(land, facecolors="#dce4d2",
                                      edgecolors="#627b73", linewidths=.52, zorder=2))
    loc.set_xlim(-81.9, -73.34)
    loc.set_ylim(17.12, 27)
    loc.set_xticks([-81, -78, -75], ["81°W", "78°W", "75°W"])
    loc.set_yticks([18, 21, 24, 27], ["18°N", "21°N", "24°N", "27°N"])
    loc.tick_params(length=2.2, width=.45, labelsize=8.7, pad=2)
    loc.grid(color="#d6e5ec", lw=.4, zorder=1)
    for edge in loc.spines.values():
        edge.set_color("#92a6ae")
        edge.set_linewidth(.5)
    loc.text(-80.08, 24.20, "Bahamas", ha="center", va="center", weight="bold",
             bbox=dict(facecolor="#eef6fa", edgecolor="none", alpha=.85, pad=.45))
    loc.text(-77.35, 19.1, "Jamaica", ha="center", va="center", weight="bold")
    loc.text(-79.3, 21.95, "Cuba", ha="center", va="center",
             fontsize=8.8, color=gray, rotation=-22, fontstyle="italic")

    sites.axis("off")
    sites.set_xlim(0, 1)
    sites.set_ylim(10.1, -.4)
    cols = (.751, .922)
    for x, name, color in zip(cols, ("J", "IW"), (blue, rust)):
        sites.text(x, 0, name, va="center", ha="center", weight="bold", color=color)
    y = 0
    for country, keys in groups.items():
        sites.text(0, y, country, va="center", weight="bold")
        sites.axhline(y + .48, color=rule, lw=.7)
        for key in sorted(keys):
            y += 1
            sites.text(0, y, labels[key], ha="left", va="center")
            for x, selection, color, shape in zip(cols, chosen, (blue, rust), ("o", "s")):
                if key in selection:
                    sites.plot(x, y, marker=shape, color=color, markersize=6.4, lw=0)
                else:
                    sites.text(x, y, "–", color=gray, va="center", ha="center")
        y += 1.43

    dx = .25
    for i, pair in enumerate(values):
        for x, p, color in zip((i-dx, i+dx), pair, (blue, rust)):
            bars.bar(x, p, width=.35, facecolor=color, zorder=3,
                     hatch="////" if color == rust else None, edgecolor="white", lw=0)
            bars.text(x, p+.010, f"{p:.4f}%", ha="center", va="bottom", fontsize=8.6,
                      bbox=dict(facecolor="white", edgecolor="none", pad=.25))
    gap = 100 * (values[0][1] / values[0][0] - 1)
    bars.plot([-dx,-dx,dx,dx], [.428,.446,.446,.428], lw=.75, color=ink)
    bars.text(0, .456, f"{gap:.1f}% higher", ha="center", va="bottom",
              fontsize=9.0, weight="bold")
    bars.set_xlim(-.52, 1.52)
    bars.set_ylim(0, .52)
    bars.set_yticks([0,.1,.2,.3,.4])
    bars.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:.1f}%"))
    bars.set_xticks([0,1], ["Training\n"+periods[0], "Held out\n"+periods[1]])
    bars.grid(axis="y", color="#dbe4e9", lw=.6)
    bars.tick_params(axis="both", pad=2, length=2, labelsize=8.9, width=.5)
    for k in ("top", "right"):
        bars.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        bars.spines[k].set_color("#92a6ae")
        bars.spines[k].set_linewidth(.6)
    legend = [Line2D([], [], lw=0, marker="o", color=blue, markersize=6.4,
                     label="Joint choice (J)"),
              Line2D([], [], lw=0, marker="s", color=rust, markersize=6.4,
                     label="Independent-weather choice (IW)"),
              Line2D([], [], lw=0, marker="_", color=gray, markersize=6,
                     label="Not selected")]
    fig.legend(handles=legend, frameon=False, loc="lower center",
               bbox_to_anchor=(.52,.005), ncol=3, handlelength=1, columnspacing=1.6,
               handletextpad=.45, fontsize=9.5)
    return fig

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="Repository root")
    parser.add_argument("--basemap", type=Path,default=HERE/"natural_earth_land_caribbean.json")
    parser.add_argument("--natural-earth-zip",type=Path,help="Extract open land JSON from the pinned Natural Earth archive")
    parser.add_argument("--output",type=Path,help="Figure 3 output PDF")
    args = parser.parse_args()
    if args.natural_earth_zip:
        args.basemap.write_text(json.dumps(extract_land_polygons(args.natural_earth_zip),separators=(",",":"))+"\n")
    if args.repo and args.output:
        obj=lambda name:json.loads((args.repo/name).read_text())
        land = json.loads(args.basemap.read_text())["rings"]
        manifest = obj("data/hurdat_v3/candidate_regions.json")
        labels = {row["node"]: row["label"].split(",")[0]
                  for rows in manifest["regions"].values() for row in rows}
        f=figure(obj(RESULTS), land, labels)
        f.savefig(args.output, metadata={"Title":"Caribbean redundancy choices at 34 kt",
                                        "Subject":"Model results and Natural Earth 1:50m Land 4.1.0", "CreationDate":None})
    elif args.repo or args.output:
        parser.error("--repo and --output are required together for plotting")
    elif not args.natural_earth_zip:
        parser.error("Provide --repo and --output to plot, or --natural-earth-zip to rebuild the basemap")

if __name__ == "__main__":
    main()
