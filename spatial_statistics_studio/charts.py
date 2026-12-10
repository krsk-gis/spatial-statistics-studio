"""Interactive charts for the HTML reports, written in plain JavaScript.

The reports must open offline and stay a single file, so the charts are drawn
with SVG and canvas from JSON embedded in the page, without external libraries.
"""

from html import escape
import json

import numpy as np

from .i18n import tr

# Qualitative palette shared by the map and the charts (cluster 1 uses the first colour).
PALETTE = [
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#86bcb6",
    "#d37295",
    "#a0cbe8",
]
NOISE = "#9a9a9a"


def cluster_color(number):
    """Colour of a cluster numbered from 1, grey for noise (-1)."""
    return NOISE if number < 1 else PALETTE[(number - 1) % len(PALETTE)]


def _json(data):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (np.floating, float)):
            return float(value) if np.isfinite(value) else None
        if isinstance(value, np.integer):
            return int(value)
        return value

    return json.dumps(clean(data), ensure_ascii=False).replace("</", "<\\/")


def condensed_tree(tree_data, output_numbers, distance_unit="m"):
    """HDBSCAN condensed tree as an icicle plot. output_numbers maps tree labels to output cluster numbers."""
    for node in tree_data["nodes"]:
        number = output_numbers.get(node["label"], 0) if node["label"] >= 0 else 0
        node["number"] = number
        node["color"] = cluster_color(number) if number > 0 else None
    labels = {
        "distance": tr("Distance (log scale)"),
        "cluster": tr("Cluster {0}"),
        "selected": tr("selected"),
        "candidate": tr("not selected"),
        "size": tr("points at birth"),
        "stability": tr("stability"),
        "birth": tr("appears below distance"),
        "root": tr("all points"),
    }
    data = _json({"tree": tree_data, "labels": labels})
    html = (
        '<div class="chart" id="tree-chart"><div class="chart-tip"></div>'
        '<svg viewBox="0 0 960 520" role="img"></svg>'
        f'<p class="chart-note">{escape(tr("Each bar is a candidate cluster. Moving down, the distance threshold shrinks: the bar narrows as points drop out and splits where a cluster falls apart. Its width is the number of points still in it. Coloured bars are the selected clusters, in the colours of the map. Grey bars were not selected because their parent or their children formed more stable clusters."))}</p></div>'
    )
    script = f"""
(function() {{
  const D = {data}, T = D.tree, L = D.labels;
  const box = document.getElementById('tree-chart'), svg = box.querySelector('svg'), tip = box.querySelector('.chart-tip');
  const W = 960, H = 520, m = {{l: 74, r: 24, t: 26, b: 26}};
  const ns = 'http://www.w3.org/2000/svg';
  // Vertical axis: distance on a log scale, the largest distance at the top.
  let lamMin = Infinity;
  T.nodes.forEach(n => n.steps.forEach(s => {{ if (s[0] > 0 && s[0] < lamMin) lamMin = s[0]; }}));
  const dMin = 1 / T.top, dMax = (isFinite(lamMin) ? 1 / lamMin : 1 / T.top * 10) * 1.25;
  const span = Math.log(dMax) - Math.log(dMin), sx = (W - m.l - m.r) / Math.max(T.width, 1);
  const X = v => m.l + v * sx;
  const Y = lam => lam <= 0 ? m.t : m.t + Math.min(Math.max((Math.log(dMax) - Math.log(1 / Math.min(lam, T.top))) / span, 0), 1) * (H - m.t - m.b);
  const el = (name, attrs, parent) => {{ const e = document.createElementNS(ns, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]); (parent || svg).appendChild(e); return e; }};
  const fmt = v => v >= 10000 ? (v / 1000).toFixed(0) + ' km' : v >= 1000 ? (v / 1000).toFixed(1) + ' km' : v.toPrecision(3) + ' m';
  const ticks = [];
  for (let e = Math.floor(Math.log10(dMin)); e <= Math.ceil(Math.log10(dMax)); e++)
    [1, 2, 5].forEach(k => {{ const d = k * Math.pow(10, e); if (d >= dMin && d <= dMax) ticks.push(d); }});
  ticks.forEach(d => {{
    const y = Y(1 / d);
    el('line', {{x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: '#e4ece8'}});
    el('text', {{x: m.l - 8, y: y + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#153d45'}}).textContent = fmt(d);
  }});
  el('text', {{x: 14, y: H / 2, transform: `rotate(-90 14 ${{H / 2}})`, 'text-anchor': 'middle', 'font-size': 12, fill: '#153d45'}}).textContent = L.distance;
  const clip = el('clipPath', {{id: 'tree-clip'}}, el('defs', {{}}));
  el('rect', {{x: m.l, y: 0, width: W - m.l - m.r, height: H - m.b}}, clip);
  const plot = el('g', {{'clip-path': 'url(#tree-clip)'}});
  const byId = {{}}; T.nodes.forEach(n => byId[n.id] = n);
  T.nodes.forEach(n => {{
    const g = el('g', {{}}, plot), color = n.color || '#c7d3d6';
    // One outline per node: down the right edge step by step, back up the left edge.
    const right = [], left = [];
    for (let i = 0; i < n.steps.length - 1; i++) {{
      const [l0, w] = n.steps[i], l1 = n.steps[i + 1][0];
      if (w <= 0 || l1 <= l0) continue;
      const half = Math.max(w * sx, 0.8) / 2, cx = X(n.x);
      right.push([cx + half, Y(l0)], [cx + half, Y(l1)]);
      left.unshift([cx - half, Y(l1)], [cx - half, Y(l0)]);
    }}
    if (right.length) el('path', {{d: 'M' + right.concat(left).map(p => p[0].toFixed(2) + ',' + p[1].toFixed(2)).join('L') + 'Z',
      fill: color, opacity: n.color ? 0.95 : 0.75}}, g);
    if (n.children.length > 1) {{
      const xs = n.children.map(c => byId[c].x), yb = Y(byId[n.children[0]].birth);
      el('line', {{x1: X(Math.min(...xs)), x2: X(Math.max(...xs)), y1: yb, y2: yb, stroke: '#153d45', 'stroke-width': 1}}, g);
    }}
    if (n.color) {{
      const yb = Math.max(Y(n.birth) - 11, m.t - 14);
      el('circle', {{cx: X(n.x), cy: yb, r: 9, fill: n.color, stroke: '#fff', 'stroke-width': 1.5}}, g);
      el('text', {{x: X(n.x), y: yb + 4, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: '#fff'}}, g).textContent = n.number;
    }}
    g.addEventListener('mousemove', ev => {{
      const r = box.getBoundingClientRect();
      const title = n.id === T.root ? L.root : (n.number > 0 ? L.cluster.replace('{{0}}', n.number) + ' · ' + L.selected : L.candidate);
      tip.innerHTML = `<b>${{title}}</b><br>${{L.size}}: ${{n.size}}<br>${{L.stability}}: ${{n.stability.toPrecision(3)}}` +
        (n.birth > 0 ? `<br>${{L.birth}}: ${{fmt(1 / n.birth)}}` : '');
      tip.style.display = 'block'; tip.style.left = (ev.clientX - r.left + 14) + 'px'; tip.style.top = (ev.clientY - r.top + 10) + 'px';
    }});
    g.addEventListener('mouseleave', () => tip.style.display = 'none');
  }});
}})();
"""
    return html, script


def reachability(ordering, reach, core, labels, output_numbers, feature_ids, eps=None, distance_unit="m", intervals=()):
    """OPTICS reachability plot with a draggable cut line (DBSCAN-equivalent clusters below it)."""
    order = np.asarray(ordering)
    ordered_numbers = [int(output_numbers.get(int(v), 0)) if v >= 0 else 0 for v in np.asarray(labels)[order]]
    # Xi clusters as brackets: nesting level, and the cluster number when the bracket is an innermost cluster.
    brackets = []
    for start, end in intervals:
        level = sum(1 for a, b in intervals if a <= start and end <= b and (a, b) != (start, end))
        inside = set(ordered_numbers[start : end + 1])
        brackets.append([int(start), int(end), level, inside.pop() if len(inside) == 1 and 0 not in inside else 0])
    data = {
        "reach": [float(v) if np.isfinite(v) else None for v in np.asarray(reach)[order]],
        "core": [float(v) if np.isfinite(v) else None for v in np.asarray(core)[order]],
        "number": [int(output_numbers.get(int(v), 0)) if v >= 0 else 0 for v in np.asarray(labels)[order]],
        "fid": [int(feature_ids[i]) for i in order],
        "palette": PALETTE,
        "noise": NOISE,
        "eps": eps,
        "brackets": brackets,
        "labels": {
            "position": tr("position"),
            "fid": "FID",
            "reach": tr("reachability ({0})").format(distance_unit),
            "core": tr("core distance ({0})").format(distance_unit),
            "cluster": tr("cluster"),
            "noise": tr("noise"),
            "cut": tr("Cut at {0} m: {1} clusters, {2}% noise"),
            "extracted": tr("Clusters of the run"),
            "reset": tr("Back to the clusters of the run"),
            "axis": tr("Reachability distance ({0})").format(distance_unit),
            "order": tr("OPTICS order"),
            "infinite": tr("not reachable (start of a new region)"),
            "bracket": tr("Xi cluster {0}"),
            "outer": tr("enclosing Xi cluster, its own points count as noise"),
        },
    }
    html = (
        '<div class="chart" id="reach-chart"><div class="chart-tip"></div>'
        '<div class="chart-bar"><span class="status"></span><button type="button" class="reset">'
        f'{escape(tr("Back to the clusters of the run"))}</button></div>'
        '<canvas width="1920" height="760"></canvas>'
        f'<p class="chart-note">{escape(tr("Points are shown in OPTICS order. Valleys are dense regions, peaks separate them. Drag the horizontal line to see which clusters a DBSCAN-like cut at that distance would give. Scroll to zoom along the order, double-click to show all points."))}{" " + escape(tr("Bars under the plot mark the Xi clusters. Coloured bars are numbered clusters, dashed grey bars are enclosing clusters. Points under a grey bar but under no coloured bar count as noise.")) if len(intervals) else ""}</p></div>'
    )
    script = f"""
(function() {{
  const D = {_json(data)}, L = D.labels, n = D.reach.length;
  const box = document.getElementById('reach-chart'), cv = box.querySelector('canvas'), ctx = cv.getContext('2d');
  const tip = box.querySelector('.chart-tip'), status = box.querySelector('.status'), reset = box.querySelector('.reset');
  const finite = D.reach.filter(v => v !== null), top = (finite.length ? Math.max(...finite) : 1) * 1.08;
  const levels = D.brackets.length ? Math.max(...D.brackets.map(b => b[2])) + 1 : 0;
  if (levels) cv.height = 760 + levels * 26;
  const W = cv.width, H = cv.height, m = {{l: 120, r: 30, t: 30, b: 70 + levels * 26}};
  let lo = 0, hi = n, cut = null, numbers = D.number.slice(), dragging = false;
  const colour = k => k > 0 ? D.palette[(k - 1) % D.palette.length] : D.noise;
  const Y = v => m.t + (1 - Math.min(v, top) / top) * (H - m.t - m.b);
  const V = y => (1 - (y - m.t) / (H - m.t - m.b)) * top;
  function cutLabels(eps) {{
    let k = 0; const out = new Array(n);
    for (let i = 0; i < n; i++) {{
      const far = D.reach[i] === null || D.reach[i] > eps, near = D.core[i] !== null && D.core[i] <= eps;
      if (far && near) k++;
      out[i] = far && !near ? 0 : k;
    }}
    return out;
  }}
  function describe() {{
    if (cut === null) {{ status.textContent = L.extracted; reset.style.display = 'none'; return; }}
    const ks = new Set(numbers.filter(v => v > 0)), noise = numbers.filter(v => v === 0).length;
    status.textContent = L.cut.replace('{{0}}', cut.toPrecision(4)).replace('{{1}}', ks.size)
      .replace('{{2}}', (100 * noise / n).toFixed(1));
    reset.style.display = 'inline-block';
  }}
  function draw() {{
    ctx.clearRect(0, 0, W, H);
    ctx.font = '24px system-ui, sans-serif'; ctx.fillStyle = '#153d45'; ctx.strokeStyle = '#e4ece8';
    for (let i = 0; i <= 5; i++) {{
      const v = top * i / 5, y = Y(v);
      ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(W - m.r, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(v.toPrecision(3), m.l - 10, y + 8);
    }}
    const span = hi - lo, bw = (W - m.l - m.r) / span;
    for (let i = lo; i < hi; i++) {{
      const x = m.l + (i - lo) * bw, v = D.reach[i];
      ctx.fillStyle = colour(numbers[i]);
      ctx.globalAlpha = v === null ? 0.35 : 1;
      const y = Y(v === null ? top : v);
      ctx.fillRect(x, y, Math.max(bw - (bw > 3 ? 1 : 0), 1), H - m.b - y);
    }}
    ctx.globalAlpha = 1;
    if (cut === null) for (const [s, e, level, k] of D.brackets) {{
      if (e < lo || s >= hi) continue;
      const x0 = m.l + (Math.max(s, lo) - lo) * bw, x1 = m.l + (Math.min(e + 1, hi) - lo) * bw, y = H - m.b + 16 + (levels - 1 - level) * 26;
      ctx.strokeStyle = k > 0 ? colour(k) : '#8a8a8a'; ctx.lineWidth = 6; ctx.setLineDash(k > 0 ? [] : [10, 6]);
      ctx.beginPath(); ctx.moveTo(x0 + 2, y); ctx.lineTo(x1 - 2, y); ctx.stroke();
      ctx.setLineDash([]); ctx.lineWidth = 1;
    }}
    if (cut !== null) {{
      const y = Y(cut); ctx.strokeStyle = '#153d45'; ctx.lineWidth = 3; ctx.setLineDash([12, 8]);
      ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(W - m.r, y); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
    }}
    ctx.fillStyle = '#153d45'; ctx.textAlign = 'center';
    ctx.fillText(L.order + ` (${{lo + 1}}–${{hi}})`, (m.l + W - m.r) / 2, H - 20);
    ctx.save(); ctx.translate(30, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(L.axis, 0, 0); ctx.restore();
    describe();
  }}
  function at(ev) {{
    const r = cv.getBoundingClientRect(), fx = (ev.clientX - r.left) * W / r.width, fy = (ev.clientY - r.top) * H / r.height;
    return {{fx, fy, i: Math.floor(lo + (fx - m.l) / (W - m.l - m.r) * (hi - lo)), r}};
  }}
  cv.addEventListener('mousedown', ev => {{ const p = at(ev); if (p.fy > m.t && p.fy < H - m.b) {{ dragging = true; move(p); }} }});
  window.addEventListener('mouseup', () => dragging = false);
  function move(p) {{ cut = Math.max(V(p.fy), 0); numbers = cutLabels(cut); draw(); }}
  cv.addEventListener('mousemove', ev => {{
    const p = at(ev);
    if (dragging) {{ move(p); return; }}
    if (p.i < lo || p.i >= hi || p.fx < m.l || p.fx > W - m.r) {{ tip.style.display = 'none'; return; }}
    const v = D.reach[p.i], c = D.core[p.i], k = numbers[p.i];
    const outer = cut === null && k === 0 && D.brackets.some(b => b[0] <= p.i && p.i <= b[1]);
    tip.innerHTML = `${{L.position}}: ${{p.i + 1}} · FID ${{D.fid[p.i]}}<br>${{L.reach}}: ${{v === null ? L.infinite : v.toPrecision(4)}}` +
      `<br>${{L.core}}: ${{c === null ? '–' : c.toPrecision(4)}}<br>${{L.cluster}}: ${{k > 0 ? k : L.noise}}` + (outer ? `<br><i>${{L.outer}}</i>` : '');
    tip.style.display = 'block'; tip.style.left = (ev.clientX - p.r.left + 14) + 'px'; tip.style.top = (ev.clientY - p.r.top + 10) + 'px';
  }});
  cv.addEventListener('mouseleave', () => tip.style.display = 'none');
  cv.addEventListener('wheel', ev => {{
    ev.preventDefault(); const p = at(ev), centre = Math.min(Math.max(p.i, lo), hi - 1);
    const span = Math.max(10, Math.round((hi - lo) * (ev.deltaY > 0 ? 1.25 : 0.8)));
    lo = Math.max(0, Math.round(centre - span * (centre - lo) / (hi - lo))); hi = Math.min(n, lo + span);
    draw();
  }}, {{passive: false}});
  cv.addEventListener('dblclick', () => {{ lo = 0; hi = n; draw(); }});
  reset.addEventListener('click', () => {{ cut = null; numbers = D.number.slice(); draw(); }});
  draw();
}})();
"""
    return html, script


def heatmaps(tables, row_title, column_title, row_values, column_values, reference=None):
    """Tabbed heat-map tables. tables: list of (title, matrix, lower_is_better, format)."""
    tabs, panels = [], []
    for k, (title, matrix, reverse, fmt) in enumerate(tables):
        matrix = np.asarray(matrix, float)
        finite = matrix[np.isfinite(matrix)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        rows = []
        for i, rv in enumerate(row_values):
            cells = [f"<td>{escape(str(rv))}</td>"]
            for j, cvv in enumerate(column_values):
                value = matrix[i, j]
                if np.isfinite(value):
                    share = 0.5 if high == low else (value - low) / (high - low)
                    if reverse:
                        share = 1 - share
                    shade = int(round(245 - 150 * share))
                    color = f"rgb({shade},{int(round(250 - 80 * share))},{int(round(240 - 120 * share))})"
                    ink = "#fff" if share > 0.75 else "#153d45"
                    mark = " ★" if reference == (i, j) else ""
                    cells.append(f'<td style="background:{color};color:{ink}">{fmt.format(value)}{mark}</td>')
                else:
                    cells.append("<td>–</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        head = (
            f"<tr><th>{escape(row_title)} \\ {escape(column_title)}</th>"
            + "".join(f"<th>{escape(str(c))}</th>" for c in column_values)
            + "</tr>"
        )
        tabs.append(f'<button type="button" data-k="{k}" class="{"on" if k == 0 else ""}">{escape(title)}</button>')
        panels.append(
            f'<div class="table-wrap heat-panel" data-k="{k}" style="display:{"block" if k == 0 else "none"}">'
            f'<table class="heat"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
    note = escape(
        tr(
            "★ marks the reference setting. Darker cells mean higher values, except for the noise share, where darker means less noise."
        )
    )
    html = (
        f'<div class="chart" id="heat-chart"><div class="chart-bar">{"".join(tabs)}</div>{"".join(panels)}'
        f'<p class="chart-note">{note}</p></div>'
    )
    script = """
(function() {
  const box = document.getElementById('heat-chart');
  box.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
    box.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    box.querySelectorAll('.heat-panel').forEach(p => p.style.display = p.dataset.k === b.dataset.k ? 'block' : 'none');
  }));
})();
"""
    return html, script


def box_plots(names, values, labels, numbers):
    """One horizontal box plot per variable, one box per cluster, in the units of the field.

    Boxes show the quartiles, the whiskers reach the most extreme value within 1.5 × IQR, the dot
    is the mean. Plain SVG with tooltips, so the report stays a single offline file.
    """
    parts = []
    for v, name in enumerate(names):
        column = np.asarray(values[:, v], float)
        finite = column[np.isfinite(column)]
        if not finite.size:
            continue
        low, high = float(finite.min()), float(finite.max())
        if high <= low:
            high = low + 1.0
        rows = len(numbers)
        height = 46 + 24 * rows
        X = lambda value: 120 + 600 * (value - low) / (high - low)  # noqa: E731
        items = [f'<svg viewBox="0 0 760 {height}" role="img" aria-label="{escape(str(name))}">']
        for tick in np.linspace(low, high, 5):
            items.append(
                f'<path d="M{X(tick):.1f} 8 V{height - 30}" stroke="#dce6df"/>'
                f'<text x="{X(tick):.1f}" y="{height - 14}" text-anchor="middle" font-size="11">{tick:.4g}</text>'
            )
        for row, number in enumerate(numbers):
            data = column[(labels == number) & np.isfinite(column)]
            y = 20 + 24 * row
            items.append(
                f'<text x="112" y="{y + 4}" text-anchor="end" font-size="11">{escape(tr("Cluster {0}").format(number))}</text>'
            )
            if not data.size:
                continue
            q1, median, q3 = np.quantile(data, [0.25, 0.5, 0.75])
            reach = 1.5 * (q3 - q1)
            inside = data[(data >= q1 - reach) & (data <= q3 + reach)]
            lo, hi = float(inside.min()), float(inside.max())
            color = cluster_color(number)
            tip = (
                f"{tr('Cluster {0}').format(number)} · n={data.size} · {tr('Mean')} {data.mean():.4g} · "
                f"{tr('Median')} {median:.4g} · Q1 {q1:.4g} · Q3 {q3:.4g}"
            )
            items.append(
                f"<g><title>{escape(tip)}</title>"
                f'<path d="M{X(lo):.1f} {y} H{X(q1):.1f} M{X(q3):.1f} {y} H{X(hi):.1f} '
                f'M{X(lo):.1f} {y - 5} V{y + 5} M{X(hi):.1f} {y - 5} V{y + 5}" stroke="{color}" stroke-width="1.5"/>'
                f'<rect x="{X(q1):.1f}" y="{y - 8}" width="{max(X(q3) - X(q1), 1):.1f}" height="16" '
                f'fill="{color}" fill-opacity=".35" stroke="{color}"/>'
                f'<path d="M{X(median):.1f} {y - 8} V{y + 8}" stroke="{color}" stroke-width="2.5"/>'
                f'<circle cx="{X(data.mean()):.1f}" cy="{y}" r="3" fill="#ffffff" stroke="{color}" stroke-width="1.5"/>'
                "</g>"
            )
            outliers = data[(data < q1 - reach) | (data > q3 + reach)]
            for value in outliers[:200]:
                items.append(f'<circle cx="{X(value):.1f}" cy="{y}" r="1.8" fill="{color}" opacity=".7"/>')
        items.append("</svg>")
        parts.append(f"<h3>{escape(str(name))}</h3>" + "".join(items))
    caption = tr(
        "Box: middle half of the values (quartiles). Thick line: median. White dot: mean. Whiskers: the most extreme "
        "values within 1.5 × the box width, dots beyond them are outliers. Hover over a box for the numbers."
    )
    return "".join(parts) + f"<p>{escape(caption)}</p>"


def _axis_ticks(low, high, count=5):
    """Round tick values between low and high."""
    span = high - low
    if span <= 0:
        return [low]
    raw = span / count
    power = 10 ** np.floor(np.log10(raw))
    step = next(s * power for s in (1, 2, 2.5, 5, 10) if s * power >= raw)
    first = np.ceil(low / step) * step
    return [float(v) for v in np.arange(first, high + step * 1e-9, step)]


def variogram(series, curves, xmax, xlabel, ylabel, sill=None, range_=None, caption=""):
    """Semivariogram chart in plain SVG with tooltips.

    series: list of (label, colour, lag, gamma, pairs); point area grows with the number of pairs.
    curves: list of (label, colour, h, gamma, dashed).
    """
    values = [np.asarray(g, float) for _, _, _, g, _ in series] + [np.asarray(g, float) for _, _, _, g, _ in curves]
    finite = np.concatenate([v[np.isfinite(v)] for v in values] or [np.array([1.0])])
    ymax = max(float(finite.max()) if finite.size else 1.0, float(sill or 0)) * 1.08 or 1.0
    xmax = float(xmax) or 1.0
    X = lambda v: 78 + 650 * v / xmax  # noqa: E731
    Y = lambda v: 260 - 230 * v / ymax  # noqa: E731
    items = [f'<svg viewBox="0 0 760 320" role="img" aria-label="{escape(ylabel)}">']
    for tick in _axis_ticks(0, ymax):
        items.append(
            f'<path d="M78 {Y(tick):.1f} H728" stroke="#dce6df"/>'
            f'<text x="70" y="{Y(tick) + 4:.1f}" text-anchor="end" font-size="11">{tick:.4g}</text>'
        )
    for tick in _axis_ticks(0, xmax):
        items.append(
            f'<path d="M{X(tick):.1f} 30 V260" stroke="#eef3f0"/>'
            f'<text x="{X(tick):.1f}" y="278" text-anchor="middle" font-size="11">{tick:.5g}</text>'
        )
    items.append('<path d="M78 30 V260 H728" stroke="#153d45" fill="none"/>')
    if sill is not None and np.isfinite(sill):
        items.append(
            f'<path d="M78 {Y(sill):.1f} H728" stroke="#af9164" stroke-dasharray="5 4"/>'
            f'<text x="726" y="{Y(sill) - 5:.1f}" text-anchor="end" font-size="11" fill="#7d6440">'
            f'{escape(tr("Sill"))} {sill:.4g}</text>'
        )
    if range_ is not None and np.isfinite(range_) and range_ <= xmax:
        items.append(
            f'<path d="M{X(range_):.1f} 30 V260" stroke="#af9164" stroke-dasharray="5 4"/>'
            f'<text x="{X(range_) - 4:.1f}" y="252" text-anchor="end" font-size="11" fill="#7d6440">'
            f'{escape(tr("Range"))} {range_:.4g}</text>'
        )
    for label, colour, h, g, dashed in curves:
        h, g = np.asarray(h, float), np.asarray(g, float)
        ok = np.isfinite(h) & np.isfinite(g)
        points = " ".join(f"{X(a):.2f},{Y(b):.2f}" for a, b in zip(h[ok], g[ok]))
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        items.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2"{dash}/>')
    largest = max([int(np.nanmax(p)) for _, _, _, _, p in series if len(p) and np.nanmax(p) > 0] or [1])
    for label, colour, lag, gamma, pairs in series:
        for a, b, n in zip(lag, gamma, pairs):
            if not (np.isfinite(a) and np.isfinite(b)) or n <= 0:
                continue
            radius = 2.5 + 4.5 * np.sqrt(n / largest)
            tip = f"{label} · {xlabel}: {a:.5g} · γ: {b:.5g} · {tr('pairs')}: {int(n)}"
            items.append(
                f'<circle cx="{X(a):.2f}" cy="{Y(b):.2f}" r="{radius:.2f}" fill="{colour}" fill-opacity=".75" '
                f'stroke="#fff"><title>{escape(tip)}</title></circle>'
            )
    items.append(f'<text x="403" y="306" text-anchor="middle" font-size="13">{escape(xlabel)}</text></svg>')
    legend = " · ".join(
        [f'<span style="color:{c}">● {escape(label)}</span>' for label, c, *_ in series]
        + [f'<span style="color:{c}">— {escape(label)}</span>' for label, c, *_ in curves]
    )
    note = f'<p class="chart-note">{escape(caption)}</p>' if caption else ""
    return f'<div class="chart"><p>{escape(ylabel)}</p>{"".join(items)}{legend}{note}</div>'


def _ramp(share):
    """Light to dark sequential colour for a share between 0 and 1 (the colours of the plugin)."""
    stops = [(255, 253, 247), (189, 245, 220), (88, 225, 178), (22, 141, 112), (21, 61, 69)]
    share = min(max(float(share), 0.0), 1.0) * (len(stops) - 1)
    i = min(int(share), len(stops) - 2)
    t = share - i
    rgb = [round(a + (b - a) * t) for a, b in zip(stops[i], stops[i + 1])]
    return "rgb({},{},{})".format(*rgb)


def variogram_map(gamma, pairs, half, axis_label, caption=""):
    """Variogram map: semivariance by lag vector (east–west and north–south components), north up."""
    gamma = np.asarray(gamma, float)
    cells = gamma.shape[0]
    finite = gamma[np.isfinite(gamma)]
    low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    size = 420 / cells
    X = lambda v: 70 + 420 * (v + half) / (2 * half)  # noqa: E731
    Y = lambda v: 450 - 420 * (v + half) / (2 * half)  # noqa: E731
    items = [
        f'<svg viewBox="0 0 640 500" role="img" aria-label="{escape(tr("Variogram map"))}" style="max-width:640px">'
    ]
    for row in range(cells):
        for col in range(cells):
            value = gamma[row, col]
            x0 = 70 + col * size
            y0 = 450 - (row + 1) * size
            dx = -half + (col + 0.5) * 2 * half / cells
            dy = -half + (row + 0.5) * 2 * half / cells
            if np.isfinite(value):
                share = 0.5 if high == low else (value - low) / (high - low)
                fill = _ramp(share)
                tip = f"Δx {dx:.4g} · Δy {dy:.4g} · γ {value:.4g} · {tr('pairs')}: {int(pairs[row, col])}"
            else:
                fill = "#eeeeee"
                tip = f"Δx {dx:.4g} · Δy {dy:.4g} · {tr('no pairs')}"
            items.append(
                f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{size + 0.3:.2f}" height="{size + 0.3:.2f}" fill="{fill}">'
                f"<title>{escape(tip)}</title></rect>"
            )
    items.append('<rect x="70" y="30" width="420" height="420" fill="none" stroke="#153d45"/>')
    items.append(f'<path d="M{X(0):.1f} 30 V450 M70 {Y(0):.1f} H490" stroke="#153d45" stroke-opacity=".35"/>')
    for tick in _axis_ticks(-half, half, 4):
        items.append(
            f'<text x="{X(tick):.1f}" y="468" text-anchor="middle" font-size="11">{tick:.4g}</text>'
            f'<text x="62" y="{Y(tick) + 4:.1f}" text-anchor="end" font-size="11">{tick:.4g}</text>'
        )
    items.append(
        f'<text x="280" y="492" text-anchor="middle" font-size="12">'
        f'{escape(tr("East–west lag"))} ({escape(axis_label)})</text>'
        f'<text x="16" y="240" transform="rotate(-90 16 240)" text-anchor="middle" font-size="12">'
        f'{escape(tr("North–south lag"))} ({escape(axis_label)})</text>'
        f'<text x="{X(0):.1f}" y="22" text-anchor="middle" font-size="12" font-weight="700">N</text>'
    )
    stops = "".join(f'<stop offset="{i / 8:.3f}" stop-color="{_ramp(1 - i / 8)}"/>' for i in range(9))
    items.append(
        f'<defs><linearGradient id="vmap-ramp" x1="0" y1="0" x2="0" y2="1">{stops}</linearGradient></defs>'
        '<rect x="520" y="60" width="22" height="350" fill="url(#vmap-ramp)" stroke="#bfd5cd"/>'
    )
    for i in range(5):
        share = i / 4
        y = 410 - 350 * share
        items.append(
            f'<path d="M542 {y:.1f} h5" stroke="#153d45"/>'
            f'<text x="551" y="{y + 4:.1f}" font-size="11">{(low + share * (high - low)):.4g}</text>'
        )
    items.append('<text x="520" y="50" font-size="12">γ</text></svg>')
    note = f'<p class="chart-note">{escape(caption)}</p>' if caption else ""
    return f'<div class="chart">{"".join(items)}{note}</div>'


def scatter(observed, predicted, xlabel, ylabel, labels=None, caption="", limit=3000):
    """Observed against predicted values with the 1:1 line."""
    o, p = np.asarray(observed, float), np.asarray(predicted, float)
    ok = np.isfinite(o) & np.isfinite(p)
    index = np.flatnonzero(ok)
    if len(index) > limit:
        index = index[np.linspace(0, len(index) - 1, limit).astype(int)]
    if not len(index):
        return ""
    low = float(min(o[index].min(), p[index].min()))
    high = float(max(o[index].max(), p[index].max()))
    if high <= low:
        high = low + 1.0
    pad = 0.04 * (high - low)
    low, high = low - pad, high + pad
    X = lambda v: 78 + 420 * (v - low) / (high - low)  # noqa: E731
    Y = lambda v: 450 - 420 * (v - low) / (high - low)  # noqa: E731
    items = [f'<svg viewBox="0 0 540 500" role="img" aria-label="{escape(ylabel)}" style="max-width:560px">']
    for tick in _axis_ticks(low, high, 5):
        items.append(
            f'<path d="M78 {Y(tick):.1f} H498 M{X(tick):.1f} 30 V450" stroke="#eef3f0"/>'
            f'<text x="70" y="{Y(tick) + 4:.1f}" text-anchor="end" font-size="11">{tick:.4g}</text>'
            f'<text x="{X(tick):.1f}" y="468" text-anchor="middle" font-size="11">{tick:.4g}</text>'
        )
    items.append(
        f'<rect x="78" y="30" width="420" height="420" fill="none" stroke="#153d45"/>'
        f'<path d="M{X(low):.1f} {Y(low):.1f} L{X(high):.1f} {Y(high):.1f}" stroke="#af9164" stroke-dasharray="6 4"/>'
    )
    for i in index:
        name = f"{labels[i]} · " if labels is not None else ""
        tip = f"{name}{xlabel}: {o[i]:.5g} · {ylabel}: {p[i]:.5g}"
        items.append(
            f'<circle cx="{X(o[i]):.2f}" cy="{Y(p[i]):.2f}" r="3.2" fill="#087b5c" fill-opacity=".7">'
            f"<title>{escape(tip)}</title></circle>"
        )
    items.append(
        f'<text x="288" y="492" text-anchor="middle" font-size="12">{escape(xlabel)}</text>'
        f'<text x="16" y="240" transform="rotate(-90 16 240)" text-anchor="middle" font-size="12">'
        f"{escape(ylabel)}</text>"
        "</svg>"
    )
    note = f'<p class="chart-note">{escape(caption)}</p>' if caption else ""
    return f'<div class="chart">{"".join(items)}{note}</div>'
