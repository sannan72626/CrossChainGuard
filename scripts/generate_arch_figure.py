#!/usr/bin/env python3.11
"""Generate the CrossChainGuard system architecture figure (fig_arch.pdf/png)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

ROOT    = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

BLUE   = "#2563EB"
ORANGE = "#EA580C"
GREEN  = "#16A34A"
GRAY   = "#64748B"
PURPLE = "#7C3AED"
TEAL   = "#0D9488"
RED    = "#DC2626"
LBLUE  = "#DBEAFE"
LORANGE= "#FED7AA"
LGREEN = "#D1FAE5"
LGRAY  = "#F1F5F9"
LPURPLE= "#EDE9FE"
LTEAL  = "#CCFBF1"

def box(ax, x, y, w, h, text, subtext=None,
        fc="#EFF6FF", ec=BLUE, lw=1.5, fontsize=8.5, subfontsize=7):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.03",
                          facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y + (0.08 if subtext else 0), text,
            ha="center", va="center", fontsize=fontsize, fontweight="bold",
            color=ec, zorder=4)
    if subtext:
        ax.text(x, y - 0.13, subtext,
                ha="center", va="center", fontsize=subfontsize,
                color=GRAY, style="italic", zorder=4)

def arrow(ax, x0, y0, x1, y1, color=GRAY, lw=1.2, style="->"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color,
                                lw=lw, connectionstyle="arc3,rad=0.0"),
                zorder=2)

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.2)
ax.axis("off")

# ── Title ────────────────────────────────────────────────────────────────────
ax.text(5.5, 5.0, "CrossChainGuard Architecture",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#1e293b")

# ── Input ────────────────────────────────────────────────────────────────────
box(ax, 0.85, 3.8, 1.4, 0.5, "Solidity\nSource", None, fc="#F8FAFC", ec=GRAY)

# ── Stage 1: Source Prioritisation ──────────────────────────────────────────
box(ax, 2.4, 3.8, 1.5, 0.65,
    "① Source", "Prioritisation",
    fc="#FFF7ED", ec=ORANGE, lw=1.8)
ax.text(2.4, 3.35, "−38.5% tokens\n+0.090 macro-F1",
        ha="center", fontsize=6.5, color=ORANGE, style="italic")

arrow(ax, 1.56, 3.8, 1.63, 3.8, color=GRAY)
arrow(ax, 3.16, 3.8, 3.23, 3.8, color=GRAY)

# ── Split to two branches ────────────────────────────────────────────────────
# SLM branch (top)
box(ax, 4.65, 4.55, 1.55, 0.55,
    "② QLoRA SLM", "Qwen2.5-Coder-1.5B\n37.6M trainable / 4-bit NF4",
    fc=LBLUE, ec=BLUE, lw=1.8)

# RGCN branch (bottom)
box(ax, 4.65, 3.05, 1.55, 0.55,
    "③ Tree-sitter +\nRGCN", "35 node types · 3 edge types\n2 layers, mean-pool → 128-d",
    fc=LTEAL, ec=TEAL, lw=1.8)

# Branch arrows
ax.annotate("", xy=(3.87, 4.55), xytext=(3.24, 3.8),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2,
                            connectionstyle="arc3,rad=-0.3"), zorder=2)
ax.annotate("", xy=(3.87, 3.05), xytext=(3.24, 3.8),
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2,
                            connectionstyle="arc3,rad=0.3"), zorder=2)

# Output dim labels
ax.text(5.44, 4.28, "256-d\nenc_embed", ha="center", fontsize=6.5, color=BLUE)
ax.text(5.44, 2.78, "128-d\ngraph_embed", ha="center", fontsize=6.5, color=TEAL)

arrow(ax, 5.44, 4.27, 6.28, 3.82, color=BLUE)
arrow(ax, 5.44, 2.90, 6.28, 3.22, color=TEAL)

# ── Stage 4: Fusion ──────────────────────────────────────────────────────────
box(ax, 7.05, 3.52, 1.35, 0.7,
    "④ Feature\nFusion",
    "LayerNorm(cat)\n→ 384-d fused",
    fc=LPURPLE, ec=PURPLE, lw=1.8)

# Tabular branch
box(ax, 5.9, 2.15, 1.25, 0.45,
    "Tabular (16-d)", "→ 32-d projection",
    fc="#FEF9C3", ec="#B45309", lw=1.2, fontsize=7.5)
ax.annotate("", xy=(6.95, 3.17), xytext=(6.53, 2.38),
            arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0,
                            connectionstyle="arc3,rad=-0.2"), zorder=2)
ax.text(7.35, 2.55, "T3: 416-d\nfused_t3",
        ha="center", fontsize=6.5, color=PURPLE, style="italic")

arrow(ax, 7.73, 3.52, 8.1, 3.52, color=GRAY)

# ── Stage 5: Task Heads ───────────────────────────────────────────────────────
box(ax, 9.05, 4.45, 1.6, 0.55,
    "T1 Head",
    "8-class multi-label\nVulnerability",
    fc=LBLUE, ec=BLUE, lw=1.5)
box(ax, 9.05, 3.52, 1.6, 0.55,
    "T2 Head",
    "Binary\nBridge Exploit",
    fc=LGREEN, ec=GREEN, lw=1.5)
box(ax, 9.05, 2.59, 1.6, 0.55,
    "T3 Head",
    "9-class\nHoneypot",
    fc=LORANGE, ec=ORANGE, lw=1.5)

ax.annotate("", xy=(8.23, 4.45), xytext=(7.84, 3.6),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1,
                            connectionstyle="arc3,rad=-0.25"), zorder=2)
arrow(ax, 7.84, 3.52, 8.23, 3.52, color=GREEN)
ax.annotate("", xy=(8.23, 2.59), xytext=(7.84, 3.44),
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1,
                            connectionstyle="arc3,rad=0.25"), zorder=2)

# ── Output labels ─────────────────────────────────────────────────────────────
ax.text(10.5, 4.45, "macro-F1\n0.747±0.003",
        ha="center", va="center", fontsize=7, color=BLUE, fontweight="bold")
ax.text(10.5, 3.52, "macro-F1\n0.688",
        ha="center", va="center", fontsize=7, color=GREEN, fontweight="bold")
ax.text(10.5, 2.59, "AUC=0.9997\nbinary F1=0.926",
        ha="center", va="center", fontsize=7, color=ORANGE, fontweight="bold")

arrow(ax, 9.86, 4.45, 10.08, 4.45, color=BLUE)
arrow(ax, 9.86, 3.52, 10.08, 3.52, color=GREEN)
arrow(ax, 9.86, 2.59, 10.08, 2.59, color=ORANGE)

# ── Masked MTL loss label ─────────────────────────────────────────────────────
ax.text(9.05, 1.85,
        "Masked Multi-Task Loss  $\\mathcal{L} = \\sum_k \\mathbf{1}[\\tau_i{=}k]\\,\\mathcal{L}_k$",
        ha="center", fontsize=7.5, color=GRAY, style="italic",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=GRAY, lw=0.8))

# ── Legend ────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(fc=LBLUE,   ec=BLUE,   label="Semantic branch (SLM)"),
    mpatches.Patch(fc=LTEAL,   ec=TEAL,   label="Structural branch (RGCN)"),
    mpatches.Patch(fc=LPURPLE, ec=PURPLE, label="Feature fusion"),
    mpatches.Patch(fc="#FFF7ED", ec=ORANGE, label="Source prioritisation"),
]
ax.legend(handles=legend_items, loc="lower left", fontsize=7,
          framealpha=0.9, ncol=2, bbox_to_anchor=(0.0, 0.01))

plt.tight_layout(pad=0.4)
for ext in ["pdf", "png"]:
    p = FIG_DIR / f"fig_arch.{ext}"
    plt.savefig(p, dpi=180, bbox_inches="tight")
    print(f"  saved {p.name}")
plt.close()
print("Architecture figure done.")
