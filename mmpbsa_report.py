#!/usr/bin/env python
"""MMPBSA post-processing wrapper: parse gmx_MMPBSA output, generate plots and HTML report."""

import argparse
import base64
import csv
import glob
import io
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_energy_table(lines, start_idx):
    """Parse an energy component table starting after the header line.

    Returns (dict of {component: (avg, std, sem)}, index after table).
    """
    data = {}
    i = start_idx
    blank_count = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("="):
            break
        if line == "":
            blank_count += 1
            if blank_count >= 2:
                break
            i += 1
            continue
        blank_count = 0
        # Stop if we hit a new section header (e.g. "Receptor:", "Ligand:", "Differences")
        if re.match(r"^(Receptor|Ligand|Complex|Differences|Per-residue)", line):
            break
        if line.startswith("-"):
            i += 1
            continue
        # Try to match: NAME  avg  std  sem  (name may contain spaces)
        m = re.match(r"^(.+?)\s{2,}(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", line)
        if m:
            name = m.group(1).strip()
            avg, std, sem = float(m.group(2)), float(m.group(3)), float(m.group(4))
            data[name] = (avg, std, sem)
        i += 1
    return data, i


def parse_final_results(filepath):
    """Parse FINAL_RESULTS_MMPBSA.dat.

    Returns dict with keys: 'complex', 'receptor', 'ligand', 'delta',
    each mapping to {component: (avg, std, sem)}.
    """
    with open(filepath) as fh:
        lines = fh.readlines()

    sections = {}
    section_map = {
        "Complex:": "complex",
        "Receptor:": "receptor",
        "Ligand:": "ligand",
    }

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()

        # Detect named sections
        for header, key in section_map.items():
            if stripped == header:
                # Skip to the table header line
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("Energy Component"):
                    i += 1
                if i < len(lines):
                    i += 1  # skip header
                    data, i = parse_energy_table(lines, i)
                    sections[key] = data
                break
        else:
            # Detect Differences section
            if stripped.startswith("Differences"):
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("Energy Component"):
                    i += 1
                if i < len(lines):
                    i += 1
                    data, i = parse_energy_table(lines, i)
                    sections["delta"] = data
            else:
                i += 1
                continue
        # If we matched something above, i is already advanced
        if i < len(lines):
            continue

    return sections


def parse_per_residue(filepath):
    """Parse a per-residue decomposition file.

    Returns list of dicts with keys matching the column headers, plus 'Residue'.
    """
    with open(filepath) as fh:
        lines = fh.readlines()

    residues = []
    header_found = False
    columns = []

    for line in lines:
        stripped = line.strip()
        if not header_found:
            if stripped.startswith("Residue"):
                # Parse column names
                parts = re.split(r"\s{2,}", stripped)
                columns = [p.strip() for p in parts]
                header_found = True
            continue

        if stripped == "" or stripped.startswith("-") or stripped.startswith("="):
            continue

        # Parse residue data line: "ARG  50A   0.0000  ..."
        # The residue field may have spaces (e.g. "ARG  50A")
        # Strategy: split from right for numeric columns, rest is residue name
        nums = re.findall(r"-?\d+\.\d+", stripped)
        if not nums:
            continue
        num_expected = len(columns) - 1  # all columns except Residue
        if len(nums) < num_expected:
            continue
        nums = nums[:num_expected]

        # Residue name is everything before the first number
        first_num_pos = stripped.find(nums[0])
        res_name = stripped[:first_num_pos].strip()

        row = {"Residue": res_name}
        for col, val in zip(columns[1:], nums):
            row[col] = float(val)
        residues.append(row)

    return residues, columns


def find_per_residue_file(results_dir):
    """Look for per-residue decomposition data in the results directory."""
    # Check inside FINAL_RESULTS file first
    final = os.path.join(results_dir, "FINAL_RESULTS_MMPBSA.dat")
    if os.path.exists(final):
        with open(final) as fh:
            content = fh.read()
        if "Per-residue Decomposition:" in content:
            return final, "embedded"

    # Look for separate decomposition files
    patterns = [
        "_MMPBSA_*decomp*.dat",
        "_MMPBSA_*residue*.dat",
        "*decomp*.dat",
        "*per_residue*.dat",
        "*perresidue*.dat",
    ]
    for pat in patterns:
        matches = glob.glob(os.path.join(results_dir, pat))
        if matches:
            return matches[0], "separate"
    return None, None


def parse_per_residue_from_final(filepath):
    """Extract per-residue decomposition block from FINAL_RESULTS_MMPBSA.dat."""
    with open(filepath) as fh:
        lines = fh.readlines()

    start = None
    for idx, line in enumerate(lines):
        if "Per-residue Decomposition:" in line:
            start = idx + 1
            break

    if start is None:
        return [], []

    # Write a temporary virtual "file" content and reuse parse_per_residue
    block = lines[start:]
    # Write to a string buffer and parse
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".dat", delete=False) as tmp:
        tmp.write("Per-residue Decomposition:\n")
        tmp.writelines(block)
        tmp_path = tmp.name
    try:
        residues, columns = parse_per_residue(tmp_path)
    finally:
        os.unlink(tmp_path)
    return residues, columns


def parse_frame_data(results_dir):
    """Look for _MMPBSA_*.dat files with per-frame energy data for convergence plots.

    Returns list of (frame_index, delta_total) if found, else empty list.
    """
    # Common gmx_MMPBSA per-frame output files
    patterns = [
        "_MMPBSA_gb*.dat",
        "_MMPBSA_pb*.dat",
        "_MMPBSA_*.dat",
    ]
    for pat in patterns:
        matches = glob.glob(os.path.join(results_dir, pat))
        for fpath in sorted(matches):
            frames = _try_parse_frame_file(fpath)
            if frames:
                return frames
    return []


def _try_parse_frame_file(filepath):
    """Try to parse a per-frame energy file. Returns [(frame, energy), ...] or []."""
    frames = []
    with open(filepath) as fh:
        for line in fh:
            stripped = line.strip()
            if stripped == "" or stripped.startswith("#") or stripped.startswith("Frame"):
                continue
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    frame = int(parts[0])
                    energy = float(parts[-1])  # last column is typically total
                    frames.append((frame, energy))
                except ValueError:
                    continue
    return frames


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_energy_bar(delta_data, output_path):
    """Bar chart of delta energy components."""
    # Filter to interesting components
    components = []
    values = []
    errors = []
    for name, (avg, std, _sem) in delta_data.items():
        components.append(name.replace("DELTA ", ""))
        values.append(avg)
        errors.append(std)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in values]
    bars = ax.bar(range(len(components)), values, yerr=errors, capsize=4, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Energy (kcal/mol)")
    ax.set_title("MM/PBSA Energy Decomposition (Delta)")
    ax.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_per_residue_heatmap(residues, columns, output_path):
    """Heatmap of per-residue energy contributions."""
    if not residues:
        return
    energy_cols = [c for c in columns[1:] if c != "TOTAL"]
    if not energy_cols:
        energy_cols = columns[1:]

    res_labels = [r["Residue"] for r in residues]
    data = np.array([[r.get(c, 0.0) for c in energy_cols] for r in residues])

    fig, ax = plt.subplots(figsize=(max(8, len(energy_cols) * 1.5), max(6, len(residues) * 0.35)))
    vmax = max(abs(data.min()), abs(data.max())) if data.size else 1
    im = ax.imshow(data, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(energy_cols)))
    ax.set_xticklabels(energy_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(res_labels)))
    ax.set_yticklabels(res_labels, fontsize=8)
    ax.set_title("Per-Residue Energy Decomposition")
    plt.colorbar(im, ax=ax, label="kcal/mol")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_per_residue_total_bar(residues, output_path):
    """Bar chart of per-residue TOTAL contributions."""
    if not residues:
        return
    labels = [r["Residue"] for r in residues]
    totals = [r.get("TOTAL", 0.0) for r in residues]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.5), 6))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in totals]
    ax.bar(range(len(labels)), totals, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Energy (kcal/mol)")
    ax.set_title("Per-Residue Total Contribution")
    ax.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_convergence(frames, output_path):
    """Plot energy convergence over frames."""
    if not frames:
        return
    xs, ys = zip(*frames)
    cumavg = np.cumsum(ys) / np.arange(1, len(ys) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(xs, ys, "o-", markersize=2, alpha=0.5, label="Per-frame")
    ax.plot(xs, cumavg, "r-", linewidth=2, label="Cumulative average")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Energy (kcal/mol)")
    ax.set_title("Binding Energy Convergence")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def write_summary_csv(sections, output_path):
    """Write summary.csv from parsed sections."""
    rows = []
    for section_name in ("complex", "receptor", "ligand", "delta"):
        data = sections.get(section_name, {})
        for comp, (avg, std, sem) in data.items():
            rows.append({
                "Section": section_name,
                "Component": comp,
                "Average": avg,
                "Std_Dev": std,
                "Std_Err_Mean": sem,
            })

    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Section", "Component", "Average", "Std_Dev", "Std_Err_Mean"])
        writer.writeheader()
        writer.writerows(rows)

    return rows


def image_to_base64(filepath):
    """Read an image file and return base64 encoded string."""
    with open(filepath, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def generate_html_report(sections, residues, plot_files, output_path):
    """Generate a self-contained HTML report."""
    html_parts = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'>",
        "<title>MM/PBSA Report</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #f5f5f5; }",
        "h1 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }",
        "h2 { color: #34495e; }",
        "table { border-collapse: collapse; margin: 15px 0; width: 100%; background: white; }",
        "th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: right; }",
        "th { background: #3498db; color: white; }",
        "tr:nth-child(even) { background: #f2f2f2; }",
        "td:first-child, th:first-child { text-align: left; }",
        ".plot { margin: 20px 0; text-align: center; }",
        ".plot img { max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }",
        ".summary-box { background: white; padding: 15px; border-radius: 8px; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
        "</style>",
        "</head><body>",
        "<h1>MM/PBSA Binding Energy Report</h1>",
    ]

    # Delta summary table
    delta = sections.get("delta", {})
    if delta:
        html_parts.append("<div class='summary-box'>")
        html_parts.append("<h2>Binding Energy Summary (Delta)</h2>")
        html_parts.append("<table><tr><th>Component</th><th>Average (kcal/mol)</th><th>Std. Dev.</th><th>Std. Err. Mean</th></tr>")
        for comp, (avg, std, sem) in delta.items():
            html_parts.append(f"<tr><td>{comp}</td><td>{avg:.4f}</td><td>{std:.4f}</td><td>{sem:.4f}</td></tr>")
        html_parts.append("</table></div>")

    # Section tables for complex, receptor, ligand
    for section_name in ("complex", "receptor", "ligand"):
        data = sections.get(section_name, {})
        if data:
            html_parts.append(f"<div class='summary-box'><h2>{section_name.capitalize()}</h2>")
            html_parts.append("<table><tr><th>Component</th><th>Average (kcal/mol)</th><th>Std. Dev.</th><th>Std. Err. Mean</th></tr>")
            for comp, (avg, std, sem) in data.items():
                html_parts.append(f"<tr><td>{comp}</td><td>{avg:.4f}</td><td>{std:.4f}</td><td>{sem:.4f}</td></tr>")
            html_parts.append("</table></div>")

    # Per-residue table
    if residues:
        html_parts.append("<div class='summary-box'><h2>Per-Residue Decomposition</h2>")
        cols = [k for k in residues[0].keys()]
        html_parts.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>")
        for r in residues:
            row_html = ""
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    row_html += f"<td>{v:.4f}</td>"
                else:
                    row_html += f"<td>{v}</td>"
            html_parts.append(f"<tr>{row_html}</tr>")
        html_parts.append("</table></div>")

    # Plots - embed as base64
    for label, fpath in plot_files:
        if os.path.exists(fpath):
            b64 = image_to_base64(fpath)
            html_parts.append(f"<div class='plot'><h2>{label}</h2>")
            html_parts.append(f"<img src='data:image/png;base64,{b64}' alt='{label}'>")
            html_parts.append("</div>")

    html_parts.append("</body></html>")

    with open(output_path, "w") as fh:
        fh.write("\n".join(html_parts))


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="MMPBSA post-processing: parse results, generate plots and HTML report.")
    parser.add_argument("--results-dir", required=True, help="Directory containing gmx_MMPBSA output files")
    parser.add_argument("--output", default="mmpbsa_report", help="Output directory for report (default: mmpbsa_report)")
    args = parser.parse_args(argv)

    results_dir = os.path.abspath(args.results_dir)
    output_dir = os.path.abspath(args.output)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Parse FINAL_RESULTS_MMPBSA.dat
    final_file = os.path.join(results_dir, "FINAL_RESULTS_MMPBSA.dat")
    if not os.path.exists(final_file):
        print(f"ERROR: {final_file} not found.", file=sys.stderr)
        sys.exit(1)

    sections = parse_final_results(final_file)
    if not sections:
        print("WARNING: No energy sections parsed from FINAL_RESULTS_MMPBSA.dat", file=sys.stderr)

    # 2. Parse per-residue decomposition
    residues = []
    res_columns = []
    per_res_file, per_res_type = find_per_residue_file(results_dir)
    if per_res_file:
        if per_res_type == "embedded":
            residues, res_columns = parse_per_residue_from_final(per_res_file)
        else:
            residues, res_columns = parse_per_residue(per_res_file)

    # 3. Parse per-frame data for convergence
    frames = parse_frame_data(results_dir)

    # 4. Write summary CSV
    csv_path = os.path.join(output_dir, "summary.csv")
    write_summary_csv(sections, csv_path)
    print(f"Written: {csv_path}")

    # 5. Generate plots
    plot_files = []

    delta = sections.get("delta", {})
    if delta:
        p = os.path.join(plots_dir, "energy_components.png")
        plot_energy_bar(delta, p)
        plot_files.append(("Energy Component Decomposition", p))
        print(f"Written: {p}")

    if residues:
        p = os.path.join(plots_dir, "per_residue_heatmap.png")
        plot_per_residue_heatmap(residues, res_columns, p)
        plot_files.append(("Per-Residue Heatmap", p))
        print(f"Written: {p}")

        p = os.path.join(plots_dir, "per_residue_total.png")
        plot_per_residue_total_bar(residues, p)
        plot_files.append(("Per-Residue Total Contribution", p))
        print(f"Written: {p}")

    if frames:
        p = os.path.join(plots_dir, "convergence.png")
        plot_convergence(frames, p)
        plot_files.append(("Convergence", p))
        print(f"Written: {p}")

    # 6. Generate HTML report
    html_path = os.path.join(output_dir, "report.html")
    generate_html_report(sections, residues, plot_files, html_path)
    print(f"Written: {html_path}")

    print(f"\nReport generated in: {output_dir}")


if __name__ == "__main__":
    main()
