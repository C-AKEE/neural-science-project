"""Crossed bootstrap: share the image draws across all seeds/conditions/keeps."""
import json
from pathlib import Path

import numpy as np

from tools.decision_margin_study import CONDITIONS, FIELDS

OUT = Path("results/l6")


def main():
    design = json.loads((OUT / "design.json").read_text())
    assert design["fields"] == FIELDS and design["conditions"] == CONDITIONS
    v = np.stack([[np.load(OUT / f"seed{s}_p{p}.npy") for p in (60, 70)] for s in range(5)])
    assert v.shape == (5, 2, len(design["images"]), len(CONDITIONS), len(FIELDS))
    get = lambda field: v[..., FIELDS.index(field)]
    delta = (get("acc")[..., 2] - get("acc")[..., 0])
    assert np.allclose(delta, get("rescued")[..., 2] - get("lost")[..., 2])
    rng = np.random.default_rng(1129)
    ns, _, ni = delta.shape
    w = rng.multinomial(ni, np.full(ni, 1/ni), size=5000) / ni
    sw = rng.multinomial(ns, np.full(ns, 1/ns), size=5000) / ns

    def summary(x):
        assert x.shape == (ns, ni)
        draws = ((w @ x.T) * sw).sum(1)
        return dict(mean=float(x.mean()), ci=np.quantile(draws, [.025, .975]).tolist())

    result = {"seed_deltas": delta.mean(2).tolist(),
              "primary": summary(delta.mean(1)), "interaction": summary(delta[:, 1]-delta[:, 0]),
              "by_keep": [summary(x) for x in delta.transpose(1, 0, 2)], "conditions": {}}
    for k, name in enumerate(CONDITIONS):
        a = {}
        for field in FIELDS[:12]:
            z = get(field)[..., k]
            a[field] = dict(by_keep=z.mean((0, 2)).tolist(), **summary(z.mean(1)))
            a[field]["vs_native"] = summary((z-get(field)[..., 0]).mean(1))
            a[field]["p70_minus_p60"] = summary(z[:, 1] - z[:, 0])
        # Secondary: attribute changes in the fixed-rival error rate by
        # averaging mean-first and residual-first replacement orders.
        old = get("pair_error")[..., 0]
        new = get("pair_error")[..., k]
        mean_only = get("mean_only_error")[..., k]
        residual_only = get("residual_only_error")[..., k]
        mean_part = .5 * ((mean_only-old) + (new-residual_only))
        a["error_change_mean_component"] = summary(mean_part.mean(1))
        a["error_change_residual_component"] = summary((new-old-mean_part).mean(1))
        a["covariance_slope"] = float(get("cov_xy")[..., k].mean() / get("cov_xx")[..., k].mean())
        a["max_sorted_error"] = float(get("max_sorted_error")[..., k].max())
        result["conditions"][name] = a
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
