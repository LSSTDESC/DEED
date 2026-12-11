"""/compare -- every loaded dataset overplotted.

The plot_many.py views in the new layout: all loaded chains in one getdist
figure, all loaded sacc files in shared data-vector and n(z) views (qp n(z)
files join the n(z) view), and the covariance of one chosen file. The deferred comparison modes (ratio / pull to a
reference, covariance difference) belong on this page too.
"""
import dash
from dash import html
from dash.dependencies import Input, Output

from deed_core import datasets_of_kind, load_dataset_bundle, load_qp_nz, nz_mean_z, qp_nz_info
from deed_ui import card, empty_state, make_chain_view, make_nz_view, make_sacc_tabs, provenance_alert, register_view_callbacks, swatch

### The home page: comparing what is loaded is what DEED has always opened on.
### /compare redirects here, so the obvious URL works too
dash.register_page(__name__, path = "/", name = "Compare", order = 1, redirect_from = ["/compare"], title = "DEED -- Compare")

layout = html.Div(
    [
        html.Div(
            [
                html.H4("Compare", className = "mb-1"),
                html.P(
                    "Every loaded dataset overplotted: chains in one triangle plot, sacc files in shared "
                    "data-vector and n(z) views, qp n(z) files in the n(z) view. Colors and symbols match the sidebar.",
                    className = "text-body-secondary mb-0",
                ),
            ],
            className = "deed-page-header",
        ),
        html.Div(id = "cmp-content"),
    ]
)


def make_sacc_summary(saccs):
    """ make_sacc_summary

        Inputs:
        - saccs (list of dict): sacc dataset entries

        Outputs:
        - one line per file: swatch, label, data points, tracers, covariance (html.Div)
    """
    rows = []
    for entry in saccs:
        _, df, _, _, tracers, has_cov = load_dataset_bundle(entry["path"])
        rows.append(
            html.Div(
                [
                    swatch(entry),
                    html.Span(entry["label"], className = "fw-semibold me-2"),
                    html.Span(
                        f"{len(df)} data points · {len(tracers)} tracers · covariance {'yes' if has_cov else 'no'}",
                        className = "small text-body-secondary",
                    ),
                ],
                className = "d-flex align-items-center gap-2 mb-1",
            )
        )
    return html.Div(rows, className = "mb-3")


def make_qp_summary(nzs):
    """ make_qp_summary

        Inputs:
        - nzs (list of dict): qp n(z) dataset entries

        Outputs:
        - one line per file: swatch, label, qp type, curves and their mean z (html.Div)
    """
    rows = []
    for entry in nzs:
        info  = qp_nz_info(entry["path"])
        nz_df = load_qp_nz(entry["path"])
        means = ", ".join(f"{name} {nz_mean_z(nz_df[nz_df['tracer'] == name]):.2f}" for name in info["names"])
        rows.append(
            html.Div(
                [
                    swatch(entry),
                    html.Span(entry["label"], className = "fw-semibold me-2"),
                    html.Span(f"qp {info['pdf_type']} · {info['n_rows']} curves · mean z: {means}", className = "small text-body-secondary"),
                ],
                className = "d-flex align-items-center gap-2 mb-1",
            )
        )
    return html.Div(rows, className = "mb-3")


@dash.callback(Output("cmp-content", "children"), Input("dataset-store", "data"))
def update_compare_content(datasets):
    chains = datasets_of_kind(datasets, "chain")
    saccs  = datasets_of_kind(datasets, "sacc")
    nzs    = datasets_of_kind(datasets, "nz")

    if not chains and not saccs and not nzs:
        return empty_state("Add a dataset in the sidebar -- a local .sacc / chain .txt / qp n(z) file, or a Data Registry dataset_id.")

    children = []
    if chains:
        children.append(
            card(
                f"MCMC chains ({len(chains)})",
                make_chain_view(chains, "cmp"),
                subtitle = "Only parameters every chain has can be overplotted. Hover for statistics, click a panel to pin them.",
            )
        )
    if saccs:
        ### qp n(z) files are overlaid in the sacc views' n(z) tab, so they can
        ### be checked against the n(z) stored in the sacc files
        title = f"sacc files ({len(saccs)})" + (f" + qp n(z) ({len(nzs)})" if nzs else "")
        children.append(
            card(
                title,
                [make_sacc_summary(saccs), make_qp_summary(nzs) if nzs else None, make_sacc_tabs(saccs, "cmp", nzs)],
                subtitle = "Filled markers are positive values, open markers |negative|."
                           + (" The qp n(z) files are in the n(z) tab." if nzs else ""),
            )
        )
    elif nzs:
        children.append(
            card(
                f"qp n(z) files ({len(nzs)})",
                [make_qp_summary(nzs), provenance_alert(nzs), *make_nz_view(nzs, "cmp")],
                subtitle = "Each curve normalized to unit area. Hover for its mean redshift.",
            )
        )
    return children


register_view_callbacks("cmp", select = lambda datasets: datasets or [])
