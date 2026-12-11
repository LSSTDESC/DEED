"""/registry -- search the DESC Data Registry and add datasets from it.

Searches the working schema (the same one --registry-id and the sidebar's
dataset_id box resolve against) by name, owner and file type. Each result that
DEED can load gets an "Add" button, which goes through the app's single
dataset-store callback (registry-add pattern ids, see app.py).

.sacc and .txt results are recognised by extension. Anything that might be a qp
n(z) file -- .hdf5 / .h5, or a path with no real extension -- is opened and
checked when the search runs (see classify_rows), so only real n(z) files get
an Add button.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import dash
import dash_bootstrap_components as dbc
import pandas as pd
from dash import dcc, html
from dash.dependencies import Input, Output, State

from deed_core import (
    DEED_READER_CONFIG,
    DEED_REGISTRY_CONFIG_ENV,
    KIND_LABELS,
    REGISTRY_MAX_ROWS,
    qp_nz_reason,
    registry_access,
    registry_dataset_path,
    search_registry,
)
from deed_ui import card, empty_state

dash.register_page(__name__, path = "/registry", name = "Registry", order = 2, title = "DEED -- Registry")

LOADABLE_EXTENSIONS = {".sacc": "sacc", ".txt": "chain"}

### HDF5 extensions, queried by the default "loadable" search. Only opening a
### file tells a qp n(z) apart from the many other HDF5 products (catalogs,
### maps), so these results are checked by content and the rest dropped.
HDF5_EXTENSIONS = (".hdf5", ".h5")

### Extensions known not to be HDF5, so not worth opening. Anything else that
### isn't .sacc / .txt is checked: registry paths often have no extension, or
### end in a version number (txpipe_..._0.2.0) that looks like one.
NOT_HDF5_EXTENSIONS = {".parquet", ".pq", ".fits", ".fit", ".gz", ".csv", ".hsp", ".hs", ".yaml", ".yml",
                       ".png", ".pdf", ".pkl", ".pickle", ".npy", ".npz", ".json", ".dat", ".ran"}

### Threads for the content checks: each mostly waits on CFS, and h5py's global
### lock still lets the waits overlap (53 HDF5 results: 3.7 s serial, 1.6 s here)
CHECK_THREADS = 16

layout = html.Div(
    [
        html.Div(
            [
                html.H4("Data Registry", className = "mb-1"),
                html.P(
                    "Search the DESC Data Registry's working schema and add datasets to the sidebar.",
                    className = "text-body-secondary mb-0",
                ),
            ],
            className = "deed-page-header",
        ),
        card(
            "Search",
            [
                dbc.Row(
                    [
                        dbc.Col([dbc.Label("Name contains", className = "small mb-1"),
                                 dbc.Input(id = "reg-name", type = "text", size = "sm", placeholder = "e.g. chain_3x2pt")], md = 4),
                        dbc.Col([dbc.Label("Owner contains", className = "small mb-1"),
                                 dbc.Input(id = "reg-owner", type = "text", size = "sm", placeholder = "e.g. sajkov")], md = 3),
                        dbc.Col([dbc.Label("File type", className = "small mb-1"),
                                 dbc.Select(id = "reg-type", size = "sm", value = "loadable",
                                            options = [{"label": "Files DEED can load", "value": "loadable"},
                                                       {"label": ".sacc only", "value": ".sacc"},
                                                       {"label": ".txt (chains) only", "value": ".txt"},
                                                       {"label": ".hdf5 (qp n(z) and others)", "value": ".hdf5"},
                                                       {"label": "Any type", "value": "any"}])], md = 3),
                        dbc.Col(dbc.Button("Search", id = "reg-search", n_clicks = 0, color = "primary", size = "sm", className = "w-100"),
                                md = 2, className = "d-flex align-items-end"),
                    ],
                    className = "g-2",
                ),
            ],
        ),
        dcc.Store(id = "reg-results-store"),
        dcc.Loading(html.Div(id = "reg-results"), type = "dot"),
    ]
)


@dash.callback(
    Output("reg-results-store", "data"),
    Input("reg-search", "n_clicks"),
    Input("reg-name", "n_submit"),
    Input("reg-owner", "n_submit"),
    State("reg-name", "value"),
    State("reg-owner", "value"),
    State("reg-type", "value"),
)
def run_search(n_clicks, name_submit, owner_submit, name, owner, extension):
    """ run_search

        Runs on page load (no filters: the newest datasets) and on every search.
        The results go to a store rather than straight into the table, so adding
        a dataset can re-render the table's buttons without re-querying.
    """
    ### The registry ANDs its filters, so "any loadable extension" is one query
    ### per extension, merged here. Files with no extension can't be matched by
    ### extension, so they only turn up under "Any type"
    loadable   = extension == "loadable"
    extensions = (list(LOADABLE_EXTENSIONS) + list(HDF5_EXTENSIONS)) if loadable else [None if extension in (None, "", "any") else extension]
    try:
        frames = [search_registry(name = name, owner = owner, extension = ext) for ext in extensions]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    df = pd.concat(frames).drop_duplicates("dataset_id").sort_values("dataset_id", ascending = False)
    df["creation_date"] = df["creation_date"].astype(str).str[:10]
    ### Datasets stored outside the registry have no relative_path (NaN, which
    ### is truthy and not a str, and isn't valid JSON either): make nulls None
    df = df.astype(object).where(df.notna(), None)

    rows = classify_rows(df.to_dict("records"))
    if loadable:
        rows = [r for r in rows if r["kind"]]
    return {"rows": rows[:REGISTRY_MAX_ROWS]}


def classify_rows(rows):
    """ classify_rows

        Inputs:
        - rows (list of dict): registry search results

        Process:
        - Sets each row's "kind" -- "sacc", "chain", "nz", or None if DEED can't
        load it -- and, for a file checked by content and turned down, "why".
        .sacc and .txt go by extension. Any other path that could be HDF5 is
        resolved to its absolute path and run through the same check the Add
        button and the sidebar use (deed_core.qp_nz_reason), in parallel threads.
        Both lookups are cached, so repeating a search is quick.

        Outputs:
        - rows (list of dict), the same dicts, updated
    """
    def extension(row):
        return os.path.splitext(row["relative_path"] or "")[1].lower()

    to_check = []
    for row in rows:
        row["kind"], row["why"] = LOADABLE_EXTENSIONS.get(extension(row)), None
        if row["kind"] is None and extension(row) not in NOT_HDF5_EXTENSIONS:
            to_check.append(row)

    def check(row):
        path = registry_dataset_path(row["dataset_id"])
        if path is None:
            return None, "not stored by the Data Registry (no path to open)"
        if not os.path.isfile(path):
            return None, "a directory, not a file"
        reason = qp_nz_reason(path)
        return ("nz", None) if reason is None else (None, reason)

    if to_check:
        with ThreadPoolExecutor(max_workers = CHECK_THREADS) as pool:
            for row, (kind, why) in zip(to_check, pool.map(check, to_check)):
                row["kind"], row["why"] = kind, why
    return rows


@dash.callback(
    Output("reg-results", "children"),
    Input("reg-results-store", "data"),
    Input("dataset-store", "data"),
)
def render_results(results, datasets):
    if not results:
        return None
    if "error" in results:
        return dbc.Alert(["Registry search failed: ", html.Code(results["error"])], color = "danger")

    rows = results["rows"]
    if not rows:
        return empty_state("No datasets match.")

    loaded_ids = {d["origin"].split(":", 1)[1] for d in (datasets or []) if d["origin"].startswith("registry:")}
    body = []
    for r in rows:
        kind   = r.get("kind")
        loaded = str(r["dataset_id"]) in loaded_ids
        if loaded:
            action = dbc.Badge("loaded", color = "success")
        elif kind:
            action = dbc.Button("Add", id = {"type": "registry-add", "index": int(r["dataset_id"])},
                                n_clicks = 0, size = "sm", color = "primary", outline = True)
        else:
            ### Say why a checked file was turned down, on hover
            action = html.Span("not loadable", title = r.get("why") or None,
                               className = "small text-body-secondary text-nowrap" + (" deed-why" if r.get("why") else ""))
        body.append(
            html.Tr(
                [
                    html.Td(r["dataset_id"], className = "text-end"),
                    html.Td([html.Div(r["name"], className = "fw-semibold text-break"),
                             html.Div(r["description"] or "", className = "small text-body-secondary deed-clamp")]),
                    html.Td(r["version_string"]),
                    html.Td(r["owner"]),
                    html.Td(dbc.Badge(KIND_LABELS[kind], color = "secondary") if kind else os.path.splitext(r["relative_path"] or "")[1] or "--"),
                    html.Td(r["creation_date"]),
                    html.Td(action, className = "text-end"),
                ]
            )
        )
    capped = f" (newest {REGISTRY_MAX_ROWS} shown)" if len(rows) >= REGISTRY_MAX_ROWS else ""
    return card(
        f"{len(rows)} dataset{'s' if len(rows) != 1 else ''}{capped}",
        [access_note(), dbc.Table(
            [
                html.Thead(html.Tr([html.Th("id", className = "text-end"), html.Th("Name"), html.Th("Version"), html.Th("Owner"),
                                    html.Th("Type"), html.Th("Created"), html.Th("")])),
                html.Tbody(body),
            ],
            size       = "sm",
            hover      = True,
            responsive = True,
            className  = "mb-0 align-middle",
        )],
    )


def access_note():
    """ access_note

        Outputs:
        - which registry account DEED is connected as: a quiet line when it is
        read-only, a warning when it could write (see deed_core.open_registry),
        or None before the first connection
    """
    access = registry_access()
    if access is None:
        return None
    if access["can_write"]:
        return dbc.Alert(
            [
                html.Strong("Connected with write access "),
                f"(account {access['user']}, config {access['config']}). DEED only reads from the registry: put an "
                f"owner-only copy of the shared .reader_config at {DEED_READER_CONFIG}, or point ${DEED_REGISTRY_CONFIG_ENV} at one.",
            ],
            color = "warning", className = "py-2 small",
        )
    state = "read-only" if access["can_write"] is False else "privileges unchecked"
    return html.Div(f"Connected as {access['user'] or 'unknown'} ({state}).", className = "small text-body-secondary mb-2")
