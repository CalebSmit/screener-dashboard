"""A read as plain text, for the owner to look at in a terminal (BUILD-ORDER.md milestone 4).
Nothing here is published; the page's own rendering arrives with the view."""

from .models import DIMENSIONS

DIM_NAMES = {"business_quality": "Business quality", "financial_strength": "Financial strength",
             "risk_red_flags": "Risks and red flags", "fundamental_momentum": "Recent direction",
             "capital_allocation": "Use of cash"}
STATUS = {"agreed": "agreed", "one_apart": "one apart", "settled_by_third": "settled by a third read",
          "split": "contested", "cannot_assess": "could not assess"}


def _falsifier(f) -> str:
    if f is None:
        return "removed (its sentence failed the word or number check)"
    if f["checkable"]:
        return f'{f["text"]} [code will test: {f["metric"]} {f["direction"]} {f["threshold"]}, {f["by"]}]'
    return f'{f["text"]} [cannot be tested from reported figures: {f["reason"]}]'


def _point(p) -> list[str]:
    cited = f', decided {p["cited_by_judge"]} score(s)' if p.get("cited_by_judge") else ""
    return [f'  {p["point_id"]} {DIM_NAMES[p["dimension"]]} (support: {p["support"]}'
            + (f', {", ".join(p["issues"])}' if p["issues"] else "") + cited + ")",
            f'     {p["claim"]}',
            f'     "{p["quote"]}"',
            f'     {p["source_label"]}' + (f' - {p["url"]}' if p.get("url") else ""),
            f'     Would be wrong if: {_falsifier(p["falsifier"])}']


def render(entry: dict, top: int = 3) -> str:
    head = f'{entry["ticker"]}  {entry.get("company") or ""}  ({entry.get("sector") or ""})'
    if entry["state"] != "read":
        return f'{head}\n  Not read: {entry["state"]}' + (f' ({entry["reason"]})' if entry.get("reason") else "")
    lines = [head, f'  {entry["summary"] or "(no summary)"}']
    q = "no Q (fewer than three parts scored)" if entry["q"] is None else f'Q {entry["q"]:+.3f}, a {entry["a"]:.3f}'
    lines.append(f'  {q}, places {entry["places"]:+d}, {entry["usable_dims"]} of 5 parts usable'
                 + ("; hard flag in filings" if any(f.get("level") == "hard" for f in entry.get("flags") or []) else ""))
    lines.append("  Parts (each read, then the result):")
    for d in DIMENSIONS:
        v = entry["dimensions"][d]
        runs = " / ".join(x for x in (v["run1"], v["run2"], v["run3"]) if x is not None).replace("cannot_assess", "n/a")
        combined = "" if v["combined"] is None else f' -> {v["combined"]:+.1f}'
        lines.append(f'    {DIM_NAMES[d]:<20} {runs:<14} {STATUS[v["status"]]}{combined}')
        if v.get("reason"):
            lines.append(f'      {v["reason"]}')
        if v.get("contested_note"):
            lines.append(f'      Contested: {v["contested_note"]}')
    for side, title in (("bull", "For"), ("bear", "Against")):
        pts = sorted(entry[side], key=lambda p: -(p.get("cited_by_judge") or 0))
        lines.append(f'  {title} ({len(pts)} point(s) survived; top {min(top, len(pts))}):')
        for p in pts[:top]:
            lines += _point(p)
    if entry.get("pre_mortem"):
        lines.append("  If it went wrong: " + " ".join(entry["pre_mortem"]))
    flags = [f["text"] + (f', filed {f["filed"]}' if f.get("filed") else "") for f in entry.get("flags") or []]
    lines.append("  Flags in filings: " + ("; ".join(flags) if flags else "none found"))
    if entry.get("headline_metrics"):
        lines.append("  Measures management stresses: " + ", ".join(entry["headline_metrics"]))
    if entry.get("data_gaps"):
        lines.append("  Gaps: " + "; ".join(entry["data_gaps"][:6]))
    prior, plain = entry.get("prior") or {}, entry.get("plain") or {}
    fmt = lambda x: "n/a" if x is None else f"{x:+.3f}"
    lines.append(f'  Logged, never shown: name-only prior Q {fmt(prior.get("q"))}; plain-setup Q {fmt(plain.get("q"))}')
    return "\n".join(lines)
