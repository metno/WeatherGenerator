"""Run a Plotly Dash map for picking WeatherGenerator HEALPix cells."""

import argparse
import base64
import json
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import astropy.units as u
import astropy_healpix as hp
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update

from weathergen.latent_decoder.geometry import LEVEL, LON_SHIFT

REGIONS = {
    "Globe": ([-180, 180], [-90, 90]),
    "Europe": ([-25, 50], [34, 82]),
    "Northern America": ([-180, -40], [5, 85]),
    "Southern America": ([-85, -30], [-60, 15]),
    "Africa": ([-25, 60], [-40, 40]),
    "Oceania": ([100, 240], [-55, 25]),
    "Asia": ([25, 180], [-10, 82]),
    "Antarctica": ([-180, 180], [-90, -55]),
}
LEVELS = range(max(6, LEVEL) + 1)
DEFAULT_REGION = "Globe"
DEFAULT_TOOL = "lasso-add"
CENTRES, KEPT = 1, 2


def icon(name):
    paths = {
        "undo": '<path d="M9 5 4 10l5 5M4 10h10a6 6 0 0 1 0 12" transform="translate(0 -3)"/>',
        "clear": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5"/>',
        "save": '<path d="M12 3v12m-5-5 5 5 5-5M5 16v4h14v-4"/>',
        "globe": '<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/>'
        '<path d="M3 12h18"/>',
        "grid": '<rect x="4" y="4" width="16" height="16" rx="3"/>'
        '<path d="M4 10h16M4 15h16M10 4v16M15 4v16"/>',
        "lasso": '<path d="M7 17c-3-1-4-3-4-6 0-5 5-8 10-7s8 3 8 7-4 6-9 6H7Z"/>'
        '<path d="M7 17c0 4 2 5 4 3"/>',
        "zoom": '<rect x="7" y="2" width="10" height="20" rx="5"/><path d="M12 6v4"/>',
    }
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        'fill="none" stroke="#1d1d1f" stroke-width="1.6" '
        f'stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>'
    )
    return html.Img(
        src="data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode(),
        alt="",
        className="icon",
        **{"aria-hidden": "true"},
    )


def action_button(name, label, primary=False):
    return html.Div(
        [
            html.Button(
                icon(name),
                id="download" if name == "save" else name,
                disabled=True,
                className="icon-button" + (" icon-button-primary" if primary else ""),
                **{"aria-label": label},
            ),
            html.Span(label, className="action-tooltip", role="tooltip"),
        ],
        className="action",
    )


@lru_cache(maxsize=4)
def grid_centres(level=LEVEL, wrap=False):
    """Keep marker order equal to global cell IDs, even across the Pacific."""
    nside = 2**level
    lon, lat = hp.healpix_to_lonlat(np.arange(12 * nside**2), nside, order="nested")
    start = 0 if wrap else -180
    lon = (lon.to_value(u.deg) - LON_SHIFT - start) % 360 + start
    return lat.to_value(u.deg), lon


@lru_cache(maxsize=2)
def outlines(level=LEVEL, wrap=False):
    """Unwrap each outline around its centre and draw both sides of the antimeridian."""
    nside = 2**level
    _, lon = grid_centres(level, wrap)
    edge_lon, edge_lat = hp.boundaries_lonlat(
        np.arange(12 * nside**2), step=4, nside=nside, order="nested"
    )
    x = (edge_lon.to_value(u.deg) - LON_SHIFT - lon[:, None] + 180) % 360 - 180 + lon[:, None]
    y = edge_lat.to_value(u.deg)
    cells = []
    for xs, ys in zip(x, y, strict=True):
        polygon = []
        for i, (px, py) in enumerate(zip(xs, ys, strict=True)):
            if abs(abs(py) - 90) < 1e-8:
                # At a pole the adjoining edges need separate longitudes.
                polygon.extend([(xs[i - 1], py), (xs[(i + 1) % len(xs)], py)])
            else:
                polygon.append((px, py))
        xs, ys = np.asarray([*polygon, polygon[0]], dtype=np.float32).T
        pieces = [(xs, ys)]
        if xs.min() < (0 if wrap else -180):
            pieces.append((xs + 360, ys))
        if xs.max() > (360 if wrap else 180):
            pieces.append((xs - 360, ys))
        cells.append(pieces)
    return cells


def coordinates(cells, ids):
    x, y = [], []
    for cell in ids:
        for xs, ys in cells[cell]:
            x.extend(xs)
            y.extend(ys)
            x.append(np.nan)
            y.append(np.nan)
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)


def clicked_cell(event, level=LEVEL):
    """Use the geographic click location, not the nearest plotted centre."""
    if not event or not event.get("xvals") or not event.get("yvals"):
        return None
    lon, lat = event["xvals"][0], event["yvals"][0]
    if np.isfinite(lon) and -90 <= lat <= 90:
        return int(
            hp.lonlat_to_healpix((lon + LON_SHIFT) * u.deg, lat * u.deg, 2**level, order="nested")
        )
    return None


def selected_centres(event):
    return {
        point["pointIndex"]
        for point in (event or {}).get("points", [])
        if point["curveNumber"] == CENTRES
    }


def png_data_uri(path):
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("background must be a PNG")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


@lru_cache(maxsize=4)
def land_shape(background=False, wrap=False):
    """Keep the offline basemap below the selectable traces, including polygon holes."""
    polygons = json.loads((Path(__file__).parent / "data" / "land_50m.json").read_text())
    paths = []
    for offset in (0, 360) if wrap else (0,):
        for polygon in polygons:
            for ring in polygon:
                points = " L ".join(f"{round(lon + offset, 3)},{lat}" for lon, lat in ring)
                paths.append(f"M {points} Z")
    return {
        "type": "path",
        "path": " ".join(paths),
        "xref": "x",
        "yref": "y",
        "layer": "below",
        "fillrule": "evenodd",
        "fillcolor": "rgba(0,0,0,0)" if background else "#fcfcfd",
        "line": {"color": "#929298", "width": 0.9},
    }


def create_app(background=None):
    cells = outlines()
    x, y = coordinates(cells, range(len(cells)))
    lat, lon = grid_centres()
    figure = go.Figure(
        [
            go.Scattergl(
                x=x, y=y, mode="lines", line={"width": 0.55, "color": "rgba(40,40,44,0.18)"}
            ),
            go.Scattergl(
                x=lon,
                y=lat,
                mode="markers",
                marker={"size": 2, "color": "#515157", "opacity": 0.1},
                unselected={"marker": {"opacity": 0.1}},
            ),
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                fill="toself",
                fillcolor="rgba(29,29,31,0.23)",
                line={"width": 1.3, "color": "#1d1d1f"},
            ),
        ]
    )
    figure.update_traces(hoverinfo="skip")
    figure.update_layout(
        template="plotly_white",
        clickanywhere=True,
        dragmode=DEFAULT_TOOL.split("-")[0],
        showlegend=False,
        margin={"l": 42, "r": 24, "t": 14, "b": 34},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f0f1f3",
        font={
            "family": "-apple-system, BlinkMacSystemFont, Helvetica Neue, sans-serif",
            "color": "#85858c",
            "size": 10,
        },
        shapes=[land_shape(background=bool(background))],
        xaxis={"range": REGIONS[DEFAULT_REGION][0], "ticksuffix": "°"},
        yaxis={"range": REGIONS[DEFAULT_REGION][1], "ticksuffix": "°"},
        newselection={"line": {"color": "#1d1d1f", "width": 1.5, "dash": "dot"}},
        uirevision=DEFAULT_REGION,
    )
    figure.update_xaxes(gridcolor="rgba(0,0,0,0.045)", zeroline=False)
    figure.update_yaxes(gridcolor="rgba(0,0,0,0.045)", zeroline=False)
    if background:
        figure.add_layout_image(
            source=png_data_uri(background),
            xref="x",
            yref="y",
            x=-180,
            y=90,
            sizex=360,
            sizey=180,
            sizing="stretch",
            layer="below",
        )
    background_image = figure.layout.images[0].to_plotly_json() if background else None

    def redraw_grid(patch, level, wrap, ids):
        cells = outlines(level, wrap)
        patch["data"][0]["x"], patch["data"][0]["y"] = coordinates(cells, range(len(cells)))
        lat, lon = grid_centres(level, wrap)
        patch["data"][CENTRES]["x"] = lon
        patch["data"][CENTRES]["y"] = lat
        patch["data"][CENTRES]["selectedpoints"] = None
        patch["data"][KEPT]["x"], patch["data"][KEPT]["y"] = coordinates(cells, ids)
        patch["layout"]["shapes"] = [land_shape(bool(background), wrap)]
        if background_image:
            patch["layout"]["images"] = [background_image]
            if wrap:
                patch["layout"]["images"].append({**background_image, "x": 180})

    app = Dash(
        __name__,
        title="Cell picker · WeatherGenerator",
        assets_folder=str(Path(__file__).parent / "picker_assets"),
        assets_url_path="picker-assets",
    )
    app.layout = html.Main(
        [
            html.Header(
                [
                    html.Div(
                        [
                            html.Span(icon("globe"), className="brand-mark"),
                            html.Span("WeatherGenerator", className="wordmark"),
                        ],
                        className="brand",
                    ),
                    html.H1("Cell picker"),
                    html.P("Select, refine and export HEALPix cells.", className="subtitle"),
                ],
                className="page-header",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label([icon("lasso"), "Selection"], htmlFor="tool"),
                            dcc.Dropdown(
                                id="tool",
                                options={
                                    "lasso-add": "Lasso: add cells",
                                    "lasso-remove": "Lasso: remove cells",
                                    "select-add": "Box: add cells",
                                    "select-remove": "Box: remove cells",
                                    "pan": "Click to toggle / drag to pan",
                                },
                                value=DEFAULT_TOOL,
                                clearable=False,
                                searchable=False,
                            ),
                        ],
                        className="toolbar-field",
                    ),
                    html.Div(
                        [
                            html.Label([icon("globe"), "Region / area"], htmlFor="region"),
                            dcc.Dropdown(
                                id="region",
                                options=list(REGIONS),
                                value=DEFAULT_REGION,
                                clearable=False,
                                searchable=False,
                            ),
                        ],
                        className="toolbar-field",
                    ),
                    html.Div(
                        [
                            html.Label([icon("grid"), "HEALPix level"], htmlFor="level"),
                            dcc.Dropdown(
                                id="level",
                                options=[
                                    {
                                        "label": f"Level {level} · {12 * 4**level:,} cells",
                                        "value": level,
                                    }
                                    for level in LEVELS
                                ],
                                value=LEVEL,
                                clearable=False,
                                searchable=False,
                            ),
                        ],
                        className="toolbar-field",
                    ),
                    html.Div(
                        [
                            action_button("undo", "Undo selection"),
                            action_button("clear", "Clear selection"),
                            action_button("save", "Save cell IDs", primary=True),
                        ],
                        className="toolbar-actions",
                        role="group",
                        **{"aria-label": "Selection actions"},
                    ),
                ],
                className="toolbar",
                role="region",
                **{"aria-label": "Map controls"},
            ),
            html.Section(
                [
                    html.Div(
                        [
                            html.Div(
                                [icon("globe"), html.Span(DEFAULT_REGION, id="map-region")],
                                className="map-title",
                            ),
                            html.Div(
                                [
                                    html.Span(className="status-dot"),
                                    html.Strong(
                                        "0 cells kept", id="count", **{"aria-live": "polite"}
                                    ),
                                ],
                                className="selection-count",
                            ),
                        ],
                        className="map-heading",
                    ),
                    dcc.Graph(
                        id="map",
                        figure=figure,
                        responsive=True,
                        style={"height": "var(--map-height)"},
                        config={"scrollZoom": True, "displayModeBar": False, "doubleClick": False},
                        className="map-canvas",
                    ),
                    html.Div(
                        [
                            html.Span(
                                "Draw around cells to add them to your selection.",
                                id="map-hint",
                                **{"aria-live": "polite"},
                            ),
                            html.Span([icon("zoom"), "Scroll to zoom"], className="zoom-hint"),
                        ],
                        className="map-footer",
                    ),
                ],
                className="map-panel",
                **{"aria-label": "HEALPix selection map"},
            ),
            html.Footer(
                [
                    html.Span("Changing HEALPix level clears your selection."),
                    html.Span(
                        [
                            "Coastlines · ",
                            html.A(
                                "Natural Earth",
                                href="https://www.naturalearthdata.com/",
                                target="_blank",
                                rel="noopener noreferrer",
                            ),
                        ],
                    ),
                ],
                className="page-footer",
            ),
            dcc.Store(
                id="selection", data={"ids": [], "history": [], "level": LEVEL, "wrap": False}
            ),
            dcc.Download(id="export"),
        ],
        className="cell-picker",
    )

    app.clientside_callback(
        """function(tool, region) {
            const hints = {
                'lasso-add': 'Draw around cells to add them to your selection.',
                'lasso-remove': 'Draw around cells to remove them from your selection.',
                'select-add': 'Drag a rectangle to add cells to your selection.',
                'select-remove': 'Drag a rectangle to remove cells from your selection.',
                'pan': 'Click a cell to toggle it. Drag the map to pan.'
            };
            return [hints[tool], region];
        }""",
        Output("map-hint", "children"),
        Output("map-region", "children"),
        Input("tool", "value"),
        Input("region", "value"),
    )

    @app.callback(
        Output("map", "figure"),
        Output("selection", "data"),
        Output("count", "children"),
        Output("undo", "disabled"),
        Output("clear", "disabled"),
        Output("download", "disabled"),
        Input("map", "clickData"),
        Input("map", "selectedData"),
        Input("tool", "value"),
        Input("undo", "n_clicks"),
        Input("clear", "n_clicks"),
        Input("region", "value"),
        Input("level", "value"),
        State("selection", "data"),
        prevent_initial_call=True,
    )
    def update(click, bulk, tool, _undo, _clear, region, level, state):
        trigger = ctx.triggered_id
        patch = Patch()
        wrap = region == "Oceania"
        level_changed = level != state["level"]
        if trigger in ("tool", "region", "level") or level_changed:
            patch["layout"]["selections"] = []
            patch["layout"]["selectionrevision"] = uuid4().hex
            if trigger == "tool":
                patch["layout"]["dragmode"] = tool.split("-")[0]
            elif trigger == "region":
                x_range, y_range = REGIONS[region]
                patch["layout"]["xaxis"]["range"] = x_range
                patch["layout"]["yaxis"]["range"] = y_range
                patch["layout"]["xaxis"]["tickmode"] = "array" if wrap else "auto"
                if wrap:
                    patch["layout"]["xaxis"]["tickvals"] = [120, 150, 180, 210, 240]
                    patch["layout"]["xaxis"]["ticktext"] = [
                        "120°E",
                        "150°E",
                        "180°",
                        "150°W",
                        "120°W",
                    ]
                    patch["layout"]["xaxis"]["ticksuffix"] = ""
                else:
                    patch["layout"]["xaxis"]["ticksuffix"] = "°"
                patch["layout"]["uirevision"] = uuid4().hex
            if trigger == "level" or level_changed:
                # Discard map events sent while a new grid was still loading.
                redraw_grid(patch, level, wrap, [])
                state = {"ids": [], "history": [], "level": level, "wrap": wrap}
                return patch, state, "0 cells kept", True, True, True
            if wrap != state["wrap"]:
                redraw_grid(patch, level, wrap, state["ids"])
                return patch, {**state, "wrap": wrap}, no_update, no_update, no_update, no_update
            return patch, no_update, no_update, no_update, no_update, no_update

        ids, history = set(state["ids"]), state["history"]
        if trigger == "undo":
            if not history:
                return (no_update,) * 6
            changed, keep = history.pop()
        elif trigger == "clear":
            changed, keep = sorted(ids), False
        elif "map.clickData" in ctx.triggered_prop_ids and tool == "pan":
            cell = clicked_cell(click, level)
            changed, keep = ([] if cell is None else [cell]), cell not in ids
        elif "map.selectedData" in ctx.triggered_prop_ids and tool != "pan":
            keep = tool.endswith("-add")
            hits = selected_centres(bulk)
            changed = sorted(hits - ids if keep else hits & ids)
            if bulk:
                patch["layout"]["selections"] = []
                # Reset Plotly's drawn region without resetting the user's zoom.
                patch["layout"]["selectionrevision"] = uuid4().hex
        else:
            return (no_update,) * 6

        if changed and trigger != "undo":
            history.append([changed, not keep])
        ids = sorted(ids.union(changed) if keep else ids.difference(changed))
        selected_x, selected_y = coordinates(outlines(level, wrap), ids)
        patch["data"][KEPT]["x"] = selected_x
        patch["data"][KEPT]["y"] = selected_y
        return (
            patch,
            {**state, "ids": ids, "history": history},
            f"{len(ids)} {'cell' if len(ids) == 1 else 'cells'} kept",
            not history,
            not ids,
            not ids,
        )

    @app.callback(
        Output("export", "data"),
        Input("download", "n_clicks"),
        State("selection", "data"),
        prevent_initial_call=True,
    )
    def download(_click, state):
        data = {
            "nside": 2 ** state["level"],
            "order": "nested",
            "tokenizer_longitude_shift_degrees": LON_SHIFT,
            "global_cell_ids": state["ids"],
        }
        return {"filename": "healpix-cells.json", "content": json.dumps(data, indent=2) + "\n"}

    return app


def create_server():
    """WSGI factory for Gunicorn and hosted deployments."""
    return create_app().server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050, help="local port (default: 8050)")
    parser.add_argument("--background", type=Path, help="existing global equirectangular PNG")
    args = parser.parse_args(argv)
    try:
        app = create_app(args.background)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    app.run(host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
