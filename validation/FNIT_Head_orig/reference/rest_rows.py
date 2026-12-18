"""Expand HEAD resting-network TSVs into the three-column IDP table.

Use expand(out, networks) for rows without a header and check(out, networks,
rows) to validate just those rows. out is the derivative session directory.
The supplied networks (same schema as idp/networks.json) is authoritative.
No search for old outputs is performed. Missing values always occupy their
original positions. The field ID is retained, not replaced with a pseudo-ID.
"""
from reference_config import private_file, field_number, field_text
import csv
import json
import math
from collections.abc import Mapping
from pathlib import Path


# One-based IDs retained by Oxford bb_netmats.m. The explicit retained set
# is intentionally independent of func_idp.select_components' exclusion list.
NODES = {
    "volume_d25": (1, 2, 3, *range(5, 23)),
    "volume_d100": (*range(2,44), 45, 46, 48, 49, 50, 52, 53, 57, 58, 60, 63, 64, 93),
    "surface_d25": tuple(range(1,26)),
    "surface_d50": tuple(range(1,51)),
}
IDS_BY_NETWORK = {
    "volume_d25": (field_text('volume_small_corr'), field_text('volume_small_partial'), field_text('volume_small_amp')),
    "volume_d100": (field_text('volume_large_corr'), field_text('volume_large_partial'), field_text('volume_large_amp')),
    "surface_d25": (field_text('surface_small_corr'), field_text('surface_small_partial'), field_text('surface_small_amp')),
    "surface_d50": (field_text('surface_large_corr'), field_text('surface_large_partial'), field_text('surface_large_amp')),
}
VOLUME_IDS = tuple(str(i) for i in range(field_number('volume_small_corr'),field_number('volume_stop')))
SURFACE_IDS = tuple(str(i) for i in range(field_number('surface_small_corr'),field_number('surface_stop')))
FIELD_IDS = VOLUME_IDS + SURFACE_IDS
SPEC = {fid: (prefix, kind) for prefix, tri in IDS_BY_NETWORK.items()
        for fid, kind in zip(tri, ("full", "partial", "amplitude"))}
COUNTS = dict(zip(FIELD_IDS, (210, 1485, 210, 1485, 21, 55, 300, 1225, 300, 1225, 25, 50)))
N_ROWS = sum(COUNTS.values())
EDGE_HEADER = ["component_i_1based", "component_j_1based", "r", "fisher_z", "ukb_fixed_scale_reference_only"]
NODE_HEADER = ["component_1based", "amplitude"]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _selected(field_ids):
    if field_ids is None:
        return FIELD_IDS
    ids = [str(i) for i in field_ids]
    _require(len(set(ids)) == len(ids) and set(ids) <= set(FIELD_IDS), "Unexpected resting network IDs")
    return tuple(sorted(ids, key=int))


def _titles(fields, ids):
    if fields is None:
        with private_file('fields.tsv').open(encoding="utf-8-sig", newline="") as fp:
            fields = {row["field"]: row for row in csv.DictReader(fp, delimiter="\t")}
    result = {}
    for k in ids:
        spec = fields[k] if k in fields else fields[int(k)]
        title = spec["title"] if isinstance(spec, Mapping) else spec
        prefix, kind = SPEC[k]
        space, dim = prefix.split("_d")
        method = "component amplitudes" if kind == "amplitude" else kind+" correlation matrix"
        expected = "rfMRI " + ("surfaces " if space == "surface" else "") + method + ", dimension " + dim
        _require(title == expected, f"Unexpected title or network dimension for {k}: {title}")
        result[k] = title
    return result


def _items(k, title):
    prefix, kind = SPEC[k]
    nodes = NODES[prefix]
    for j, right in enumerate(nodes, 1):
        if kind == "amplitude":
            yield (right,), f"{title} [{prefix.split('_')[0]}, node {j}, IC{right}, amplitude]"
        else:
            # MATLAB D(triu(true(n),1)) traverses columns, not rows.
            for i, left in enumerate(nodes[:j-1], 1):
                edge = (j-1)*(j-2)//2+i
                yield (left, right), (f"{title} [{prefix.split('_')[0]}, edge {edge}, node {i} (IC{left}) "
                                      f"- node {j} (IC{right}), r]")


def _path(out, networks, k):
    entry = networks.get(k, networks.get(int(k)))
    if not entry or not entry.get("path"):
        return None
    base = Path(out)/"idp"
    prefix, _ = SPEC[k]
    expected = base/"func_bulk"/f"{k}_{prefix}.tsv"
    path = base/entry["path"]
    _require(path.resolve() == expected.resolve(), f"Unexpected input for Field {k}: {path}")
    if not path.exists():
        return None
    _require(path.is_file(), f"Network path is not a file: {path}")
    return path


def _records(path, k, title):
    """Reject malformed, duplicate, transposed or shuffled inputs, including headers."""
    prefix, kind = SPEC[k]
    if path is None:
        for _, label in _items(k, title):
            yield [k, label, float("nan")]
        return
    meta = path.parent/(prefix+"_metadata.json")
    if meta.is_file():
        data = json.loads(meta.read_text(encoding="utf-8"))
        _require(tuple(data["components_1based"]) == NODES[prefix], f"Wrong retained IC list: {prefix}")
        _require(tuple(map(str, data["network_ids"])) == IDS_BY_NETWORK[prefix],
                 f"Field ID mismatch: {prefix}")
        _require(path.name in data["files"], f"Unlisted network file: {path.name}")
    header = NODE_HEADER if kind == "amplitude" else EDGE_HEADER
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp, delimiter="\t")
        _require(next(reader, None) == header, f"Wrong network TSV header: {path.name}")
        for index, (pair, label) in enumerate(_items(k,title), 1):
            row = next(reader, None)
            _require(row is not None and len(row) == len(header), f"Missing or invalid record {k}/{index}")
            _require(tuple(row[:len(pair)]) == tuple(map(str, pair)), f"Wrong IC ordering {k}/{index}")
            value = float(row[len(pair)])  # amplitude or signed r. Never use either z column.
            _require(math.isnan(value) or (math.isfinite(value) and
                     (value >= 0 if kind == "amplitude" else abs(value) <= 1)),
                     f"Out-of-range network value {k}/{index}")
            yield [k, label, value]
        _require(next(reader, None) is None, f"Extra network records for Field {k}")


def expand(out, networks, fields=None, *, field_ids=None):
    """Return [UKB field ID, unique label, float] lists, with no header."""
    ids = _selected(field_ids)
    titles = _titles(fields, ids)
    result = []
    for k in ids:
        chunk = list(_records(_path(out, networks, k), k, titles[k]))
        _require(len(chunk) == COUNTS[k], f"Wrong expanded length for {k}")
        result.extend(chunk)
    return result


def _timecourse_check(path, prefix, columns):
    """Independent numerical audit against the final retained-node time courses."""
    import numpy as np
    from scipy.linalg import solve
    ts = path.parent/(prefix+"_timeseries.tsv")
    nodes = NODES[prefix]
    with ts.open(encoding="utf-8-sig") as fp:
        _require(fp.readline().split() == [f"IC{i}" for i in nodes], f"Time-course ICs: {prefix}")
        data = np.loadtxt(fp, ndmin=2)
    _require(data.shape[1] == len(nodes) and len(data)>1 and np.isfinite(data).all(),
             f"Invalid time-course matrix: {prefix}")
    # Direct pairwise reductions, independent of func_idp.networks.
    data = data - data.mean(axis=0)
    cov = np.empty((len(nodes), len(nodes)))
    for j in range(len(nodes)):
        cov[j,:] = np.sum(data*data[:,j,None], axis=0)/(len(data)-1)
    var = np.diag(cov)
    _require(np.all(var>0), f"Nonpositive time-course variance: {prefix}")
    identity = np.eye(len(nodes))
    rho = .5 if prefix.startswith("volume") else .1
    reg = cov / math.sqrt(float(np.mean(var**2))) + rho*identity
    prec = solve(reg, identity, assume_a="pos")
    _require(np.max(abs(np.einsum("ik,kj->ij",reg,prec)-identity)) < 1e-7,
             f"Partial-correlation precision solve failed: {prefix}")
    # Traverse the upper triangle in Fortran order without using _items().
    upper = np.triu(np.ones_like(cov,dtype=bool),1).ravel(order="F")
    full = cov / np.sqrt(np.outer(var,var))
    partial = -prec / np.sqrt(np.outer(np.diag(prec),np.diag(prec)))
    expected = [full.ravel(order="F")[upper], partial.ravel(order="F")[upper], np.sqrt(var)]
    errors = {}
    for k, reference in zip(IDS_BY_NETWORK[prefix],expected):
        if k not in columns:
            continue
        values = np.asarray(columns[k])
        valid = np.isfinite(values)
        _require(np.allclose(values[valid],reference[valid],rtol=2e-7,atol=1e-8),
                 f"Values inconsistent with {prefix} time courses: {k}")
        if valid.any():
            errors[k] = float(np.max(abs(values[valid]-reference[valid])))
    return errors


def check(out, networks, rows, fields=None, *, field_ids=None, verify_timeseries=True):
    """Audit the network rows only. Input can be Python rows or CSV reader rows.

    Returns JSON-safe counts and per-field maximum time-course discrepancies.
    Missing or unpublished network files may only correspond to literal nan rows.
    """
    ids = _selected(field_ids)
    expected = expand(out, networks, fields, field_ids=ids)
    rows = list(rows)
    _require(len(rows) == len(expected), f"Expected {len(expected)} resting network rows")
    labels = set()
    values = {k: [] for k in ids}
    for i, (actual, (k, label, value)) in enumerate(zip(rows,expected), 1):
        if isinstance(actual, Mapping):
            actual = [actual[c] for c in ("UKB field id", "IDP name", "Value")]
        _require(len(actual)==3 and str(actual[0])==k and actual[1]==label, f"Network row order or label: {i}")
        _require((k,label) not in labels, f"Repeated network entry: {i}")
        labels.add((k,label))
        observed = float(actual[2])
        if math.isnan(value):
            _require(math.isnan(observed) and str(actual[2])=="nan", f"Missing value should be nan: {i}")
        else:
            _require(observed == value and math.isfinite(observed), f"Network value changed: {i}")
        values[k].append(observed)
    counts = {k:sum(map(math.isfinite, x)) for k,x in values.items()}
    errors = {}
    if verify_timeseries:
        for prefix, tri in IDS_BY_NETWORK.items():
            active = [k for k in tri if counts.get(k,0)]
            if active:
                path = _path(out,networks,active[0])
                if (path.parent/(prefix+"_timeseries.tsv")).is_file():
                    errors.update(_timecourse_check(path,prefix,values))
    n = sum(counts.values())
    return {"rows":len(rows), "finite":n, "nan":len(rows)-n, "finite_by_field":counts,
            "timecourse_checked_fields":len(errors),"max_abs_error_by_field":errors}
