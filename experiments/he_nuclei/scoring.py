"""Calibrated eligibility and cardinality-first one-to-one center scoring."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

XY = ["x", "y"]


def assign_fibers(points, labels, widths, pitch, radius, origin=(0, 0)):
    """Distance to the union of closed native pixel rectangles of each eligible label."""
    sx, sy = pitch
    h, w = labels.shape
    rx, ry = int(np.ceil(radius/sx)), int(np.ceil(radius/sy))
    rows = []
    for x, y in np.asarray(points, dtype=float).reshape(-1, 2) - origin:
        i, j = int(np.floor(x)), int(np.floor(y))
        label = int(labels[j, i]) if 0 <= i < w and 0 <= j < h else 0
        if label in widths:
            rows.append(("inside", label, widths[label]))
            continue
        left, top = max(0,i-rx-1), max(0,j-ry-1)
        patch = labels[top:j+ry+2, left:i+rx+2]
        yy, xx = np.nonzero(patch)
        dx = np.maximum(0, abs(xx+left+0.5-x)-0.5)*sx
        dy = np.maximum(0, abs(yy+top+0.5-y)-0.5)*sy
        near = dx*dx + dy*dy <= radius**2
        ids = [int(k) for k in np.unique(patch[yy[near], xx[near]]) if k in widths]
        if len(ids) == 1:
            rows.append(("exterior", ids[0], widths[ids[0]]))
        else:
            rows.append(("exterior" if ids else "outside", None, np.nan))
    return pd.DataFrame(rows, columns=["region", "fiber_label", "min_feret_um"]).astype({"fiber_label":"Int64"})


def match(ref, pred, radius):
    ref = np.asarray(ref, dtype=float).reshape(-1,2)
    pred = np.asarray(pred, dtype=float).reshape(-1,2)
    if not len(ref) or not len(pred):
        return []
    distances = np.linalg.norm(ref[:,None] - pred[None,:], axis=2)
    # A forbidden edge costs more than every possible valid edge combined.
    cost = np.where(distances <= radius, distances, (min(distances.shape)+1)*(radius+1))
    i, j = linear_sum_assignment(cost)
    return [(int(a), int(b), float(distances[a,b])) for a,b in zip(i,j) if distances[a,b] <= radius]


def score(ref, pred, pitch, radius, core):
    """Match in the guard, then attribute events to reference centers or unmatched predictions."""
    ref = ref[ref.region != "outside"].reset_index(drop=True)
    pred = pred[pred.region != "outside"].reset_index(drop=True)
    definite = ref[ref.status == "D"].reset_index(drop=True)
    uncertain = ref[ref.status == "U"].reset_index(drop=True)
    p = pred[XY].to_numpy() * pitch
    d = definite[XY].to_numpy() * pitch
    pairs = match(d, p, radius)
    matched = {i: (j, e) for i,j,e in pairs}
    remaining = np.array(sorted(set(range(len(p))) - {j for _,j,_ in pairs}), dtype=int)
    exemptions = {remaining[j] for _,j,_ in match(uncertain[XY].to_numpy()*pitch, p[remaining], radius)}
    crowded = cKDTree(d).query_ball_point(d, 2*radius, return_length=True) > 1 if len(d) else []
    rows = []
    x, y, w, h = core

    def event(row, outcome, error=np.nan, px=np.nan, py=np.nan, crowd=False):
        if x <= row.x < x+w and y <= row.y < y+h:
            rows.append(dict(x=row.x, y=row.y, region=row.region, fiber_label=row.fiber_label,
                             min_feret_um=row.min_feret_um, outcome=outcome, error_um=error,
                             prediction_x=px, prediction_y=py, crowded=bool(crowd)))
    for i, row in enumerate(definite.itertuples()):
        if i in matched:
            j,e = matched[i]
            event(row,"TP",e,pred.x[j],pred.y[j],crowded[i])
        else:
            event(row,"FN",crowd=crowded[i])
    for j in remaining:
        event(pred.iloc[j], "exempt" if j in exemptions else "FP")
    for row in uncertain.itertuples():
        event(row, "uncertain")
    return rows


def summary(events):
    counts = events.outcome.value_counts()
    tp, fp, fn = (int(counts.get(k,0)) for k in ("TP","FP","FN"))
    errors = events.loc[events.outcome == "TP","error_um"].dropna()
    def fraction(a,b):
        return a/b if b else None
    return dict(tp=tp, fp=fp, fn=fn, uncertain=int(counts.get("uncertain",0)),
                exempt=int(counts.get("exempt",0)), precision=fraction(tp,tp+fp),
                recall=fraction(tp,tp+fn), f1=fraction(2*tp,2*tp+fp+fn),
                median_error_um=float(errors.median()) if len(errors) else None,
                p95_error_um=float(errors.quantile(.95)) if len(errors) else None)
