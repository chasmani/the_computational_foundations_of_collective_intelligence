import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx

# --- Figure / layout ---
fig = plt.figure(figsize=(10, 6), constrained_layout=True)
gs = fig.add_gridspec(nrows=3, ncols=4, width_ratios=[2, 1, 1, 1], height_ratios=[1, 1, 1])

row_titles = [
    "The Ecological Problem\n(Computational Level)",
    "Models of Computation\n(Algorithmic Level)",
    "System Architecture\n(Implementation Level)",
]
for r, title in enumerate(row_titles):
    ax = fig.add_subplot(gs[r, 0])
    ax.axis("off")
    ax.text(
        0.5, 0.5, title,
        va="center", ha="center",
        fontsize=14, fontweight="bold"
    )

# --- Top row: phase space spanning columns 1-3 ---
ax_top = fig.add_subplot(gs[0, 1:4])
ax_top.set_title("")  # keep clean
ax_top.set_xlim(0, 1)
ax_top.set_ylim(0, 1)
ax_top.set_xticks([])
ax_top.set_yticks([])
for spine in ax_top.spines.values():
    spine.set_visible(True)

# Three regions (primary colours), simple polygons
regions = [
    ([(0.00, 0.00), (0.55, 0.00), (0.35, 0.55), (0.00, 0.45)], "#4E79A7",   "A"),
    ([(0.55, 0.00), (1.00, 0.00), (1.00, 0.60), (0.70, 0.45), (0.35, 0.55)], "#59A14F",  "C"),
    ([(0.00, 0.45), (0.35, 0.55), (0.70, 0.45), (1.00, 0.60), (1.00, 1.00), (0.00, 1.00)], "#E15759", "B"),
]
for verts, color, lab in regions:
    poly = patches.Polygon(verts, closed=True, facecolor=color, alpha=0.35, edgecolor="black", linewidth=1)
    ax_top.add_patch(poly)

# Labels inside regions (A/B/C) — match your middle-row colours
region_label_specs = [
    ("1", (0.18, 0.22), "#4E79A7"),
    ("3", (0.78, 0.25), "#59A14F"),
    ("2", (0.45, 0.80), "#E15759"),
]

for lab, (x, y), col in region_label_specs:
    ax_top.text(
        x, y, lab,
        ha="center", va="center",
        fontsize=18, fontweight="bold",
        color=col
    )

# Optional axis labels (comment out if you want ultra-minimal)

ax_top.set_xlabel("Ecological axis 1", fontsize=12)
ax_top.set_ylabel("Ecological axis 2", fontsize=12)

# --- Middle row: A / B / C boxes in columns 1-3 ---
letters = [
    ("Algorithm\nClass 1", "#4E79A7"),  # muted blue
    ("Algorithm\nClass 2", "#E15759"),  # muted green
    ("Algorithm\nClass 3", "#59A14F"),  # muted red
]
mid_axes = []

box_w = 0.7   # width as fraction of subplot
box_h = 0.7   # height as fraction of subplot
lw = 6     # box line width

for j, (L, col) in enumerate(letters, start=1):
    ax = fig.add_subplot(gs[1, j])
    mid_axes.append(ax)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Centered box
    x0 = 0.5 - box_w / 2
    y0 = 0.5 - box_h / 2
    rect = patches.Rectangle(
        (x0, y0), box_w, box_h,
        fill=False,
        linewidth=lw,
        edgecolor=col
    )
    ax.add_patch(rect)

    # Big letter
    ax.text(
        0.5, 0.5, L,
        ha="center", va="center",
        fontsize=12,
        fontweight="bold",
        color=col
    )



def gray_hex(level):
    """
    level in [0,1]: 0=black, 1=white.
    Returns hex gray like '#404040'.
    """
    v = int(round(255 * level))
    v = max(0, min(255, v))
    return f"#{v:02x}{v:02x}{v:02x}"

EDGE_GRAY = "#404040"

def draw_network(ax, G, pos, node_colors):
    ax.axis("off")
    nx.draw_networkx_edges(G, pos, ax=ax, width=1, alpha=0.8, edge_color=EDGE_GRAY)
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_size=450,
        node_color=node_colors,
        linewidths=2,
        edgecolors=EDGE_GRAY
    )

    

# Pick a tight band of lighter greys around #404040 (which is 64/255 ≈ 0.251)
dark = 0.1
light = 0.8
base = 0.5

# A: single node (darker but still near the same palette)
axA = fig.add_subplot(gs[2, 1])
GA = nx.Graph(); GA.add_node(0)
posA = {0: (0, 0)}
draw_network(axA, GA, posA, node_colors=[gray_hex(dark)])

# B: collective (uniform)
axB = fig.add_subplot(gs[2, 2])
GB = nx.erdos_renyi_graph(8, 0.35, seed=1)
posB = nx.spring_layout(GB, seed=1)
draw_network(axB, GB, posB, node_colors=[gray_hex(base)] * GB.number_of_nodes())

# C: hybrid (variation: a couple darker nodes)
axC = fig.add_subplot(gs[2, 3])
GC = nx.erdos_renyi_graph(6, 0.5, seed=1)
posC = nx.spring_layout(GC, seed=2)

dark_nodes = {2}
node_colors = [gray_hex(0.3) if n in dark_nodes else gray_hex(light) for n in GC.nodes()]
draw_network(axC, GC, posC, node_colors=node_colors)


# Save
fig.savefig("figure1_rra_schematic.pdf")
fig.savefig("figure1_rra_schematic.png", dpi=600)
plt.show()

