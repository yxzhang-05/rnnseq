"""Figures and SVG/PNG export for the reconstruction notebooks."""

from io import BytesIO

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analysis import metrics


# Capacity scan plots

MODEL_LABELS = {
    "tokenwise_single": "Tokenwise",
    "final_state_single": "Whole-sequence",
    "tokenwise_ae": "Tokenwise",
    "final_state_autoencoder": "Whole-sequence",
}
MODEL_COLORS = {"Tokenwise": .23, "Whole-sequence": .72}


def plot_hidden_scan(rows):
    fig, ax = plt.subplots(figsize=(5.4, 4), layout="constrained")
    palette = plt.get_cmap("viridis")
    model_handles = []
    for model, subset in rows.groupby("model", sort=False):
        label = MODEL_LABELS[model]
        color = palette(MODEL_COLORS[label])
        model_handles.append(Line2D([], [], color=color, label=label))
        for split, style in (("train", "--"), ("test", "-")):
            stats = subset.groupby("d_hidden")[f"{split}_exact"].agg(["mean", "std"])
            ax.plot(stats.index, stats["mean"], marker="o", linestyle=style, color=color)
            if split == "test":
                sd = stats["std"].fillna(0)
                ax.fill_between(stats.index, stats["mean"] - sd, stats["mean"] + sd, color=color, alpha=.15)
    sizes = sorted(rows.d_hidden.unique())
    ax.set(xscale="log", xlabel="Hidden size", ylabel="Exact sequence accuracy", title="Single RNN",
           ylim=(0, 1.04), xticks=sizes, xticklabels=sizes)
    split_handles = [
        Line2D([], [], color="0.25", linestyle="--", label="Train"),
        Line2D([], [], color="0.25", linestyle="-", label="Test"),
    ]
    ax.legend(handles=model_handles + split_handles, ncols=2, frameon=False, fontsize=7.5,
              loc="lower right", columnspacing=.8, handlelength=1.5)
    return fig


def plot_ae_scan(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), layout="constrained", sharey=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    for ax, split in zip(axes, ("Train", "Test")):
        table = rows.pivot_table(index="d_hidden", columns="d_latent",
                                 values=f"{split.lower()}_exact", dropna=False)
        image = ax.imshow(table.values, cmap=cmap, vmin=0, vmax=1, origin="lower")
        ax.set(xlabel="Latent size", title=split,
               xticks=range(len(table.columns)), xticklabels=table.columns,
               yticks=range(len(table.index)), yticklabels=table.index)
        for (i, j), number in np.ndenumerate(table.values):
            if np.isfinite(number):
                ax.text(j, i, f"{number:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if number < .52 else "black")
    axes[0].set_ylabel("Hidden size")
    _aligned_colorbar(fig, axes[-1], image, "Exact sequence accuracy")
    return fig


# Representation and intervention plots

def plot_probes(scores):
    fig, ax = plt.subplots(figsize=(4.3, 3.5), layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    image = ax.imshow(scores, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set(title="Test probe accuracy", xlabel="Token position", ylabel="State step",
                xticks=range(scores.shape[1]), xticklabels=range(1, scores.shape[1] + 1),
                yticks=range(scores.shape[0]), yticklabels=range(1, scores.shape[0] + 1))
    _aligned_colorbar(fig, ax, image, "Accuracy")
    return fig


def _aligned_colorbar(fig, ax, image, label):
    colorbar = ax.inset_axes([1.035, 0, .044, 1], label="<colorbar>")
    bar = fig.colorbar(image, cax=colorbar, label=label)
    bar.ax.tick_params(labelsize=10)


def plot_similarity(states, train_labels, order_by):
    """Sort rows and columns separately at every timestep."""
    labels = np.asarray(train_labels)
    fig, axes = plt.subplots(1, len(states), figsize=(3.8 * len(states), 3.8),
                             squeeze=False, layout="constrained")
    steps = [labels.shape[1] - 1] if len(states) == 1 else range(len(states))
    for t, ax, hidden in zip(steps, axes[0], states):
        order = metrics.sequence_order(labels, t, order_by)
        similarity = metrics.centered_cosine(hidden.numpy())
        image = ax.imshow(similarity[np.ix_(order, order)], cmap="viridis", vmin=-1, vmax=1)
        group_tokens = labels[order, t if order_by == "current_token" else 0]
        bounds = np.r_[0, np.flatnonzero(np.diff(group_tokens)) + 1, len(order)]
        centers = (bounds[:-1] + bounds[1:] - 1) / 2
        letters = [chr(97 + token) for token in group_tokens[bounds[:-1]]]
        ax.set(xticks=centers, xticklabels=letters, yticks=centers, yticklabels=letters)
    _aligned_colorbar(fig, axes[0, -1], image, "Centered cosine")
    return fig


def plot_additive_readout(actual, reconstructed):
    fig, ax = plt.subplots(figsize=(4.3, 3.4), layout="constrained")
    positions = range(1, len(actual["by_position"]) + 1)
    ax.plot(positions, actual["by_position"], "o-", label="Actual")
    ax.plot(positions, reconstructed["by_position"], "s--", label="Additive")
    ax.set(xlabel="Token position", ylabel="Test token accuracy", xticks=positions, ylim=(0, 1.04))
    ax.legend()
    return fig


def plot_prefix_similarity(actual, additive, test_labels):
    """Compare held-out sequence pairs at fixed Hamming distance."""
    fig, ax = plt.subplots(figsize=(4.6, 3.5), layout="constrained")
    for distance, (depths, observed, fitted) in metrics.prefix_similarity(actual, additive, test_labels).items():
        line, = ax.plot(depths, observed, marker="o", label=f"Hamming {distance}")
        ax.plot(depths, fitted, color=line.get_color(), linestyle="--", marker=".")
    ax.set(title="Actual (solid) / additive (dashed)", xlabel="Longest common prefix",
                ylabel="Mean centered cosine", xticks=range(test_labels.shape[1]))
    ax.legend(fontsize=7)
    return fig


def plot_ablation(scores):
    fig, ax = plt.subplots(layout="constrained")
    positions = np.arange(1, len(next(iter(scores.values()))["by_position"]) + 1)
    colors = plt.get_cmap("viridis")(np.linspace(.18, .79, len(scores)))
    for (name, result), color in zip(scores.items(), colors):
        linestyle = "--" if name == "Original weights" else "-"
        ax.plot(positions, result["by_position"], marker="o", linestyle=linestyle, label=name, color=color)
    ax.set(xlabel="Output position", ylabel="Correct on test set",
           xticks=positions, ylim=(0, 1.04))
    ax.legend(frameon=False, fontsize=7)
    return fig


def plot_component_swap(change_rms):
    fig, ax = plt.subplots(layout="constrained")
    im = ax.imshow(change_rms, cmap="viridis", vmin=0)
    positions = range(change_rms.shape[0])
    labels = range(1, change_rms.shape[0] + 1)
    ax.set(xlabel="Swapped input position", ylabel="Output position",
           xticks=positions, xticklabels=labels, yticks=positions, yticklabels=labels)
    _aligned_colorbar(fig, ax, im, "RMS logit change")
    return fig


def plot_letter_response(response):
    """Show per-edit logit response as a fraction of the directly edited output."""
    diagonal = np.diag(response)
    scale = np.where(diagonal > 0, diagonal, np.nan)
    normalized = response / scale[None, :]
    fig, ax = plt.subplots()
    image = ax.imshow(normalized, cmap="viridis", vmin=0, vmax=1)
    positions = range(response.shape[0])
    labels = range(1, response.shape[0] + 1)
    ax.set(xlabel="Edited input position", ylabel="Output position",
           xticks=positions, xticklabels=labels, yticks=positions, yticklabels=labels)
    for (i, j), value in np.ndenumerate(normalized):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if value < .5 else "black")
    _aligned_colorbar(fig, ax, image, "Relative RMS")
    return fig


# PCA plots

TOKEN_COLORS = ("#5b8e7d", "#c97c5d", "#6c8ebf", "#b07aa1", "#9e9d57", "#6fa3a3")


def _letter_palette(letters, parent_prefix=False):
    values = np.linspace(.08, .85, len(letters))
    cmap = plt.get_cmap("viridis")
    return {
        letter: cmap(i) if parent_prefix else TOKEN_COLORS[(ord(letter) - ord("a")) % len(TOKEN_COLORS)]
        for i, letter in zip(values, letters)
    }


def _pca_legend(fig, colors):
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4, color=color, label=label)
        for label, color in colors.items()
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .98),
               ncols=min(6, len(handles)) if len(handles) <= 6 else 4, frameon=False, fontsize=8,
               handletextpad=.2, columnspacing=.85, borderaxespad=0)


def _label_axes(ax, pca):
    ratio = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%})" if np.isfinite(ratio[0]) else "PC1")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%})" if len(ratio) > 1 and np.isfinite(ratio[1]) else "PC2")


def plot_sequence_pca(states, labels, mode="final", color_by="class", components=(1, 2)):
    """Compare final-state and concatenated-trajectory PCA at sequence level."""
    points = np.asarray(states)[-1] if mode == "final" else metrics.sequence_features(states)
    pca = metrics.fit_pca(points, max(components))
    coords = pca.transform(points)
    coords = [coords[:, i - 1] if i <= coords.shape[1] else np.zeros(len(points))
              for i in components]
    fig, ax = plt.subplots(figsize=(3.8, 3.8), layout="constrained")
    legend_colors = {}
    for i, label in enumerate(sorted(set(labels))):
        color = (plt.get_cmap("tab10")(i % 10) if color_by == "class"
                 else TOKEN_COLORS[(ord(str(label)) - ord("a")) % len(TOKEN_COLORS)])
        selected = np.asarray(labels) == label
        ax.scatter(*(axis[selected] for axis in coords), s=25, alpha=.82, color=color)
        legend_colors[label] = color
    _pca_legend(fig, legend_colors)
    ratio = pca.explained_variance_ratio_
    axis_labels = [f"PC{i} ({ratio[i - 1]:.1%})" if i <= len(ratio) and np.isfinite(ratio[i - 1])
                   else f"PC{i}" for i in components]
    ax.set(xlabel=axis_labels[0], ylabel=axis_labels[1])
    return fig


def plot_prefix_pca(states, sequences, color_by):
    """Fit separately at each input step, using one state per unique prefix."""
    h = np.asarray(states)
    letters = sorted(set("".join(sequences)))
    by_parent = color_by == "parent_prefix"
    palette = _letter_palette(letters, parent_prefix=by_parent)
    fig, axes = plt.subplots(1, len(h), figsize=(3.8 * len(h), 3.8),
                             squeeze=False, layout="constrained")
    for t, (ax, hidden) in enumerate(zip(axes[0], h)):
        prefixes = np.array([seq[:t + 1] for seq in sequences])
        unique = np.unique(prefixes)
        nodes = np.stack([hidden[prefixes == prefix].mean(axis=0) for prefix in unique])
        pca = metrics.fit_pca(nodes)
        coords = metrics.project_pca(pca, nodes)
        for prefix, (x, y) in zip(unique, coords):
            if by_parent:
                base = palette[prefix[0]]
                parent = prefix[:-1]
                shade = 0 if len(parent) < 2 else .45 * (letters.index(parent[1]) / max(len(letters)-1, 1))
                if len(parent) > 2:
                    shade += .09 * (letters.index(parent[2]) / max(len(letters)-1, 1))
                color = np.asarray(base[:3]) * (1 - shade) + shade
            else:
                color = palette[prefix[-1]]
            ax.scatter(x, y, s=20, color=color)
            if t < 2 or (t < len(h) - 1 and prefix.startswith("a")):
                ax.annotate(prefix, (x, y), xytext=(3, 3), textcoords="offset points",
                            fontsize=9, color=color)
        _label_axes(ax, pca)
    _pca_legend(fig, palette)
    return fig


def plot_pooled_pca(states, labels, color_by, residuals=False):
    """Use one basis for all steps and the optional token/time residual views."""
    h = np.asarray(states)
    steps, count, units = h.shape
    labels = np.asarray(labels)
    pca = metrics.fit_pca(h.reshape(-1, units))
    panels = [("Original", h)]
    if residuals:
        if color_by == "current_token":
            tokens = labels[:, :steps].T
            token_residual = h.copy()
            for token in np.unique(tokens):
                selected = tokens == token
                token_residual[selected] -= h[selected].mean(axis=0)
            panels.append(("Token mean removed", token_residual))
        panels.append(("Timestep mean removed", h - h.mean(axis=1, keepdims=True)))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.8),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for ax, (label, panel) in zip(axes[0], panels):
        z = metrics.project_pca(pca, panel.reshape(-1, units)).reshape(steps, count, 2)
        if label == "Original":
            for path in z.transpose(1, 0, 2):
                ax.plot(*path.T, color="0.4", alpha=.10)
        for t, coords in enumerate(z):
            opacity = .35 + .6 * t / max(steps - 1, 1)
            if label == "Token mean removed":
                color = plt.get_cmap("Blues")(.3 + .6 * t / max(steps - 1, 1))
            else:
                index = t if color_by == "current_token" else 0
                color = [TOKEN_COLORS[i % len(TOKEN_COLORS)] for i in labels[:, index]]
            ax.scatter(*coords.T, c=color if isinstance(color, list) else [color],
                       alpha=opacity, s=19, edgecolors="none")
        _label_axes(ax, pca)
    letters = [chr(97 + token) for token in np.unique(labels)]
    _pca_legend(fig, _letter_palette(letters))
    if any(label == "Token mean removed" for label, _ in panels):
        handles = [Line2D([], [], marker="o", linestyle="none", markersize=4,
                          color=plt.get_cmap("Blues")(shade), label=label)
                   for label, shade in (("Earlier", .3), ("Later", .9))]
        axes[0, 1].legend(handles=handles, frameon=False, loc="upper right", fontsize=7.5,
                          handletextpad=.25, borderaxespad=.3)
    return fig


def plot_pooled_prefix_labels(states, sequences, color_by, first_letter="a"):
    """Fit on all states and label each distinct displayed prefix once."""
    hidden = np.asarray(states)
    steps, count, units = hidden.shape
    pca = metrics.fit_pca(hidden.reshape(-1, units))
    coords = metrics.project_pca(pca, hidden.reshape(-1, units)).reshape(steps, count, 2)
    selected = np.array([sequence.startswith(first_letter) for sequence in sequences])
    if not selected.any():
        raise ValueError(f"No sequences start with {first_letter!r}.")

    labels = []
    for t in range(steps):
        prefixes = np.array([sequence[:t + 1] for sequence in sequences])
        for prefix in sorted(set(prefixes[selected])):
            point = coords[t, prefixes == prefix].mean(axis=0)
            key = prefix[-1] if color_by == "current_token" else prefix[:2]
            labels.append((prefix, point, key))

    keys = sorted({key for _, _, key in labels})
    if color_by == "current_token":
        palette = _letter_palette(keys)
    else:
        cmap = plt.get_cmap("viridis")
        palette = {key: cmap(shade) for key, shade in zip(keys, np.linspace(.08, .78, len(keys)))}
        palette[first_letter] = "0.30"

    fig, ax = plt.subplots(figsize=(3.8, 3.8))
    for prefix, point, key in labels:
        ax.text(*point, prefix, color=palette[key], ha="center", va="center",
                fontsize=8)
    ax.update_datalim(np.array([point for _, point, _ in labels]))
    ax.margins(.13)
    ax.autoscale_view()
    _label_axes(ax, pca)
    return fig


# Interactive AE PCA

def save_ae_pca_3d(states_by_model, sequences, sequence_types, path):
    """Write the AE notebook's PCA views to one self-contained HTML."""
    import json

    from plotly.offline import get_plotlyjs

    sequences = np.asarray(sequences, dtype=str)
    sequence_types = np.asarray(sequence_types, dtype=str)
    views = {}

    def project(points):
        if min(points.shape) < 3:
            raise ValueError("Interactive 3D PCA requires at least three observations and units.")
        pca = metrics.fit_pca(points, n_components=3)
        axes = [f"PC{i + 1} ({ratio:.1%})" for i, ratio in enumerate(pca.explained_variance_ratio_)]
        return pca.transform(points), axes

    for name, stages in states_by_model.items():
        encoder = np.asarray(stages["encoder"][0])
        steps = []
        for t, hidden in enumerate(encoder):
            prefixes = np.array([seq[:t + 1] for seq in sequences])
            labels = np.unique(prefixes)
            points = np.stack([hidden[prefixes == label].mean(axis=0) for label in labels])
            coords, axes = project(points)
            steps.append({"xyz": coords.tolist(), "axes": axes, "prefixes": labels.tolist()})
        pooled = {}
        for stage in ("encoder", "decoder"):
            hidden = np.asarray(stages[stage][0])
            coords, axes = project(hidden.reshape(-1, hidden.shape[-1]))
            trajectories = coords.reshape(len(hidden), len(sequences), 3).transpose(1, 0, 2)
            pooled[stage] = {"xyz": trajectories.tolist(), "axes": axes}
        coords, axes = project(np.asarray(stages["latent"][0])[0])
        views[MODEL_LABELS[name]] = {
            "steps": steps, "pooled": pooled, "latent": {"xyz": coords.tolist(), "axes": axes},
        }

    dataset = {"models": views, "sequences": sequences.tolist(), "types": sequence_types.tolist(),
               "letters": list(TOKEN_COLORS), "classes": list(plt.get_cmap("tab10").colors)}
    html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AE PCA in 3D</title>
<style>
body{font:15px system-ui,sans-serif;color:#182422;margin:0 auto;padding:22px;max-width:1180px}
h1{font-size:24px;margin:0 0 12px}.controls{display:flex;flex-wrap:wrap;gap:8px 18px}
label{white-space:nowrap}select{margin-left:5px;font:inherit}p{margin:10px 0 0;color:#475550}
#plot{height: min(72vh, 730px);min-height:420px}
</style>
<script>__PLOTLY__</script></head><body>
<h1>Autoencoder PCA</h1>
<div class="controls">
  <label>Model<select id="model"></select></label>
  <label>PCA view<select id="view"></select></label>
  <label id="stepControl">Step<select id="step"></select></label>
  <label id="colorControl">Color by<select id="color"></select></label>
  <label id="pathControl"><input id="paths" type="checkbox" checked> Show trajectories</label>
</div>
<p id="description"></p><div id="plot"></div>
<script>
const data = __DATA__;
const find = id => document.getElementById(id);
const model = find("model"), view = find("view"), step = find("step"), color = find("color");
const options = (select, pairs) => {
  select.replaceChildren(...pairs.map(([value, label]) => new Option(label, value)));
};
options(model, Object.keys(data.models).map(name => [name, name]));
options(view, [["steps", "Encoder by timestep"], ["encoder", "Pooled encoder states"],
               ["decoder", "Pooled decoder states"], ["latent", "Global latent"]]);
options(step, data.models[model.value].steps.map((_, i) => [i, i + 1]));
options(color, [["type", "Sequence type"], ...[...data.sequences[0]].map((_, i) => [i, "Letter " + (i + 1)])]);
const coordinateTrace = (points, rest) => ({
  type:"scatter3d", x:points.map(p=>p[0]), y:points.map(p=>p[1]), z:points.map(p=>p[2]), ...rest
});
const letterColors = Object.fromEntries(data.letters.map((value,i)=>[String.fromCharCode(97+i),value]));
const types = [...new Set(data.types)].sort();
const typeColors = Object.fromEntries(types.map((key,i)=>[key,
  "rgb(" + data.classes[i%data.classes.length].map(x=>Math.round(255*x)).join(",") + ")"
]));
function groupPoints(points, keys, texts, palette) {
  return [...new Set(keys)].sort().map(key => {
    const subset = keys.flatMap((value,i)=>value===key ? [i] : []);
    return coordinateTrace(subset.map(i=>points[i]), {
      mode:"markers", name:key, text:subset.map(i=>texts[i]),
      hovertemplate:"%{text}<extra></extra>",
      marker:{size:4.4,color:palette[key],opacity:.84}
    });
  });
}
function render() {
  const entry=data.models[model.value], kind=view.value;
  find("stepControl").hidden = kind!=="steps";
  find("colorControl").hidden = kind!=="latent";
  find("pathControl").hidden = !(kind==="encoder"||kind==="decoder");
  let axes, traces, description;
  if (kind==="steps") {
    const t=entry.steps[+step.value];
    axes=t.axes;
    traces=groupPoints(t.xyz,t.prefixes.map(s=>s[0]),t.prefixes,letterColors);
    description="Training data · one point per observed prefix · PCA fitted separately at each timestep. Colors mark the first letter.";
  } else if (kind==="latent") {
    axes=entry.latent.axes;
    const keys=color.value==="type" ? data.types : data.sequences.map(s=>s[+color.value]);
    traces=groupPoints(entry.latent.xyz,keys,data.sequences.map((s,i)=>s+" · "+data.types[i]),
                      color.value==="type" ? typeColors : letterColors);
    description="Training data · one point per sequence. Rotate to compare PC2–PC3 or use the axis view buttons.";
  } else {
    const stage=entry.pooled[kind];
    axes=stage.axes;
    const points=stage.xyz.flat(), keys=data.sequences.flatMap((s,i)=>stage.xyz[i].map(()=>s[0]));
    const texts=data.sequences.flatMap((s,i)=>stage.xyz[i].map((_,t)=>s+" · step "+(t+1)));
    traces=groupPoints(points,keys,texts,letterColors);
    if(find("paths").checked) {
      traces.unshift(coordinateTrace(stage.xyz.flatMap(path=>[...path,[null,null,null]]),{
        mode:"lines",line:{color:"rgba(68,79,75,.19)",width:2},hoverinfo:"skip",showlegend:false
      }));
    }
    description="Training data · all sequence–timestep states in one PCA basis. Colors mark the first input letter.";
    if(kind==="decoder") description+=" Both decoders receive the whole-sequence latent at every step.";
  }
  find("description").textContent=description;
  const buttons=[
    ["3D",{x:1.5,y:1.5,z:1.2}],
    ["PC1–PC2",{x:0,y:0,z:2.3}],
    ["PC2–PC3",{x:2.3,y:0,z:0}]
  ].map(([label,eye])=>({
    label,method:"relayout",args:[{"scene.camera":{eye,up:{x:0,y:label==="PC1–PC2"?1:0,z:label==="PC1–PC2"?0:1},
      projection:{type:label==="3D"?"perspective":"orthographic"}}}]
  }));
  Plotly.react("plot",traces,{
    scene:{xaxis:{title:axes[0]},yaxis:{title:axes[1]},zaxis:{title:axes[2]},aspectmode:"cube"},
    uirevision:model.value+"/"+kind+"/"+(kind==="steps"?step.value:""), margin:{l:0,r:0,b:0,t:34},
    legend:{orientation:"h",yanchor:"top",y:0,x:.5,xanchor:"center"},
    updatemenus:[{type:"buttons",direction:"right",x:0,y:1.05,buttons}]
  },{responsive:true,displaylogo:false});
}
for (const id of ["model","view","step","color","paths"]) find(id).addEventListener("change", () => {
  if (["model","view"].includes(id)&& view.value==="latent") {
    color.value=model.value==="Whole-sequence"?"1":"type";
  }
  render();
});
render();
</script></body></html>"""
    payload = json.dumps(dataset, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(html.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", payload), encoding="utf-8")


# Figure export

def save_and_show(fig, svg_path, *, pca=False, keep_titles=False):
    """Save the vector file and display a PNG of the same Matplotlib figure."""
    from IPython.display import Image, display

    panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    square = pca or any(ax.images for ax in panels)
    axis_width = 2.40 if square else 2.75
    axis_height = axis_width if square else axis_width * 2 / 3
    left = .90 if pca else .34 if square else .79
    bottom = .54 if pca else .30 if square and len(panels) > 2 else .55
    gap = .53 if pca else .25
    has_bar = any(child.get_label() == "<colorbar>" for ax in panels for child in ax.child_axes)
    right = 1.02 if has_bar else .16
    top = .43 if fig.legends else .33 if keep_titles else .12
    plot_width = len(panels) * axis_width + (len(panels) - 1) * gap
    width = left + plot_width + right
    height = bottom + axis_height + top
    fig.set_size_inches(width, height)
    fig.set_layout_engine("none")
    for ax in fig.axes:
        if not keep_titles:
            ax.set_title("")
        ax.spines[["top", "right"]].set_visible(pca)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_linewidth(1.55)
        ax.tick_params(width=1.4, labelsize=11)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        if ax in panels:
            ax.set_aspect("auto")
            ax.set_box_aspect(1 if square else 2 / 3)
        for line in ax.lines:
            line.set_linewidth(max(line.get_linewidth(), 1.8))
    def position_panels():
        for i, ax in enumerate(panels):
            if pca and i:
                ax.set_ylabel("")
            x = left + i * (axis_width + gap)
            ax.set_position([x / width, bottom / height, axis_width / width, axis_height / height])
        for legend in fig.legends:
            legend.set_bbox_to_anchor(((left + plot_width / 2) / width,
                                       (bottom + axis_height + .045) / height))

    position_panels()
    if pca:
        fig.canvas.draw()
        label = panels[0].yaxis.label.get_window_extent()
        extra = .06 - label.x0 / fig.dpi
        if extra > 0:
            left += extra
            width += extra
            fig.set_size_inches(width, height)
            position_panels()
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    with BytesIO() as png:
        fig.savefig(png, format="png", dpi=150)
        display(Image(data=png.getvalue()))
    plt.close(fig)
