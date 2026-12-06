"""A self-contained HTML map of one or more routes: hover for details, wheel to zoom, drag to pan.

No libraries and no network, so it works in an offline demo.
"""
from html import escape
from pathlib import Path

from src.visualization.figures import land_rings

# checked as a pair for colour-blind readers on the dark surface
MODEL, REAL = "#a3a000", "#8b6cf0"
SCRIPT = """
const svg = document.querySelector('svg');
let box = [-130, -68, 312, 116], from = null;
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


def arcs(stops: list) -> str:
    """SVG path through (lat, lon) stops, each leg bent upwards like a flight map. Not great circles."""
    path = [f"M{stops[0][1]} {-stops[0][0]}"]
    for (lat1, lon1), (lat2, lon2) in zip(stops, stops[1:]):
        x, y, dx, dy = (lon1 + lon2) / 2, -(lat1 + lat2) / 2, lon2 - lon1, lat1 - lat2
        if dx or dy:
            side = 0.18 if dx >= 0 else -0.18  # the control point is always above the leg
            path.append(f"Q{x + side * dy:.2f} {y - side * dx:.2f} {lon2} {-lat2}")
    return " ".join(path)


def route_page(*routes) -> str:
    """The map as an HTML page. routes: (title, problem, plan[, label of a main-draw entry]), at most two.

    A route with the fourth item is a season as played (dashed, violet); the others are model plans.
    Equirectangular projection.
    """
    assert len(routes) <= 2
    land = "".join(f'<polygon points="{" ".join(f"{x:.2f},{-y:.2f}" for x, y in ring)}"/>' for ring in land_rings())
    layers, legend = [], []
    for n, (title, p, plan, *label) in enumerate(routes):
        direct, colour, dash = (label[0], REAL, ' stroke-dasharray="5 4"') if label else ("direct", MODEL, "")
        line = arcs(p.stops(plan))
        visits = {}
        for number, i in enumerate(p.route(plan), 1):
            e = p.events.iloc[i]
            visits.setdefault(p.place(i), []).append(
                f"{number}. {e.key} ({e.category}, {'qualifying' if e.qualifying else direct}, "
                f"{e.points:.0f} expected points)")
        # a zero-length stroke with round caps keeps its size on screen when zooming
        dots = "".join(f'<path class="dot" d="M{lon} {-lat}h0" stroke="{colour}" stroke-width="{12 if label else 9}">'
                       f'<title>{escape(chr(10).join(text))}</title></path>'
                       for (lat, lon), text in visits.items())
        glow = "" if label else f'<path class="glow" d="{line}" stroke="{colour}"/>'
        layers.append(f'<g id="r{n}">{glow}<path class="leg" d="{line}" stroke="{colour}"{dash}/>{dots}</g>')
        legend.append(f'<label><input type="checkbox" data-route="r{n}" style="accent-color:{colour}" checked> '
                      f'<b style="color:{colour}">{"- -" if label else "—"}</b> {escape(title)}</label>')
    home = routes[0][1].home
    return f"""<!doctype html><meta charset="utf-8"><title>Tournament route</title>
<style>body{{font:14px system-ui;margin:0;background:#0c111d;color:#e8ebf2}}div{{padding:0 0 8px}}
svg{{display:block;width:100%;height:calc(100vh - 40px);min-height:320px;cursor:grab;touch-action:none;
background:#121826;border-radius:12px}}polygon{{fill:#232c42;stroke:#34405c;stroke-width:.5;
vector-effect:non-scaling-stroke}}.leg,.glow{{fill:none;vector-effect:non-scaling-stroke;stroke-linecap:round}}
.leg{{stroke-width:1.8}}.glow{{stroke-width:7;opacity:.18}}.dot{{stroke-linecap:round;
vector-effect:non-scaling-stroke}}label{{margin-right:18px}}span{{color:#9aa3b8}}</style>
<div>{"".join(legend)} <span>White square: home. Hover a dot, scroll to zoom, drag to move.</span></div>
<svg viewBox="-130 -68 312 116">{land}{"".join(layers)}
<path d="M{home[1]} {-home[0]}h0" stroke="#fff" stroke-width="10" style="stroke-linecap:square;vector-effect:non-scaling-stroke"><title>home</title></path></svg>
<script>{SCRIPT}</script>"""
