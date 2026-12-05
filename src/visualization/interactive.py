"""A self-contained HTML map of one or more routes: hover for details, wheel to zoom, drag to pan.

No libraries and no network, so it works in an offline demo.
"""
from html import escape
from pathlib import Path

from src.visualization.figures import BLUE, ORANGE, land_rings

COLOURS = (BLUE, ORANGE)
SCRIPT = """
const svg = document.querySelector('svg');
let box = [-180, -85, 360, 145], from = null;
const show = () => svg.setAttribute('viewBox', box.join(' '));
const at = e => new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
svg.addEventListener('wheel', e => {
  e.preventDefault();
  const p = at(e), k = e.deltaY > 0 ? 1.15 : 1 / 1.15;
  box = [p.x - (p.x - box[0]) * k, p.y - (p.y - box[1]) * k, box[2] * k, box[3] * k]; show();
}, {passive: false});
svg.addEventListener('pointerdown', e => { from = at(e); svg.setPointerCapture(e.pointerId); });
['pointerup', 'pointercancel'].forEach(n => svg.addEventListener(n, () => { from = null; }));
svg.addEventListener('pointermove', e => {
  if (!from) return;
  const p = at(e); box[0] += from.x - p.x; box[1] += from.y - p.y; show();
});
document.querySelectorAll('input').forEach(c => c.addEventListener('change', () => {
  document.getElementById(c.dataset.route).style.display = c.checked ? '' : 'none';
}));
"""


def route_html(path: Path, *routes) -> None:
    path.write_text(route_page(*routes), encoding="utf-8")


def route_page(*routes) -> str:
    """The map as an HTML page. routes: (title, problem, plan[, label of a main-draw entry]), at most two.

    Straight lines, equirectangular projection.
    """
    land = "".join(f'<polygon points="{" ".join(f"{x:.2f},{-y:.2f}" for x, y in ring)}"/>' for ring in land_rings())
    layers, legend = [], []
    for n, ((title, p, plan, *label), colour) in enumerate(zip(routes, COLOURS)):
        direct = label[0] if label else "direct"
        line = " ".join(f"{lon},{-lat}" for lat, lon in p.stops(plan))
        visits = {}
        for number, i in enumerate(p.route(plan), 1):
            e = p.events.iloc[i]
            visits.setdefault(p.place(i), []).append(
                f"{number}. {e.key} ({e.category}, {'qualifying' if e.qualifying else direct}, "
                f"{e.points:.0f} expected points)")
        # a zero-length stroke with round caps keeps its size on screen when zooming
        dots = "".join(f'<path class="dot" d="M{lon} {-lat}h0" stroke="{colour}" stroke-width="{11 - 3 * n}">'
                       f'<title>{escape(chr(10).join(text))}</title></path>'
                       for (lat, lon), text in visits.items())
        dash = ' stroke-dasharray="4 3"' if n else ""  # the second route, readable without colour
        layers.append(f'<g id="r{n}"><polyline points="{line}" stroke="{colour}"{dash}/>{dots}</g>')
        legend.append(f'<label><input type="checkbox" data-route="r{n}" checked> '
                      f'<b style="color:{colour}">{"- -" if n else "—"}</b> {escape(title)}</label>')
    home = routes[0][1].home
    return f"""<!doctype html><meta charset="utf-8"><title>Tournament route</title>
<style>body{{font:14px system-ui;margin:12px;background:#fff;color:#111}}svg{{width:100%;height:85vh;cursor:grab;
touch-action:none}}polygon{{fill:#e8e8e8}}polyline{{fill:none;stroke-width:1.2;vector-effect:non-scaling-stroke}}
.dot{{stroke-linecap:round;vector-effect:non-scaling-stroke}}label{{margin-right:16px}}</style>
<div>{"".join(legend)} <span>■ home. Hover a dot, scroll to zoom, drag to move.</span></div>
<svg viewBox="-180 -85 360 145">{land}{"".join(layers)}
<path d="M{home[1]} {-home[0]}h0" stroke="#111" stroke-width="9" style="stroke-linecap:square;vector-effect:non-scaling-stroke"><title>home</title></path></svg>
<script>{SCRIPT}</script>"""
