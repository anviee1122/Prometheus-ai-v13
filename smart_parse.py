"""Smart parser that accepts raw JSON, key=value pairs, or plain-English numbers for lab modules."""

from __future__ import annotations

import json
import re
from typing import Any


def _num_list(raw: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)]


def _extract_kv_numbers(text: str) -> dict[str, float]:
    pairs = re.findall(r"([a-zA-Z_]+)\s*(?:=|:)\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", text)
    return {k.lower(): float(v) for k, v in pairs}


def _extract_named_lists(text: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for key, body in re.findall(r"([a-zA-Z_]+)\s*(?:=|:)\s*\[([^\]]+)\]", text):
        nums = _num_list(body)
        if nums:
            out[key.lower()] = nums
    if not out:
        for key, body in re.findall(
            r"\b([a-zA-Z_]+)\s*(?:=|:)\s*([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)",
            text,
        ):
            out[key.lower()] = _num_list(body)
    return out


def parse_lab_json_or_friendly(mode: str, query: str) -> dict[str, Any]:
    """Parse JSON or friendly plain-text / key=value syntax for any numeric/graph lab."""
    text = (query or "").strip()
    if not text:
        raise ValueError("Input cannot be empty. Click a sample preset or fill the guided fields.")

    if text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON syntax: {exc.msg}. Try a sample preset or key=value format.") from exc

    kv = _extract_kv_numbers(text)
    lists = _extract_named_lists(text)
    bare_nums = _num_list(text)

    if mode == "bayesian":
        m = re.search(r"(\d+)\s*(?:/|out of)\s*(\d+)", text, re.IGNORECASE)
        if m and "successes" not in kv:
            kv["successes"] = float(m.group(1))
            kv["trials"] = float(m.group(2))
        if "successes" in kv and "trials" in kv:
            return {
                "alpha": kv.get("alpha", 1.0),
                "beta": kv.get("beta", 1.0),
                "successes": int(kv["successes"]),
                "trials": int(kv["trials"]),
            }
        if len(bare_nums) >= 4:
            return {
                "alpha": bare_nums[0],
                "beta": bare_nums[1],
                "successes": int(bare_nums[2]),
                "trials": int(bare_nums[3]),
            }
        if len(bare_nums) == 2:
            return {"alpha": 1.0, "beta": 1.0, "successes": int(bare_nums[0]), "trials": int(bare_nums[1])}

    if mode == "montecarlo":
        if {"mean", "sd", "threshold"} <= set(kv):
            return {"mean": kv["mean"], "sd": kv["sd"], "threshold": kv["threshold"]}
        if len(bare_nums) >= 3:
            return {"mean": bare_nums[0], "sd": bare_nums[1], "threshold": bare_nums[2]}

    if mode == "ode":
        if {"damping", "frequency", "time"} <= set(kv):
            return {"damping": kv["damping"], "frequency": kv["frequency"], "time": kv["time"]}
        if len(bare_nums) >= 3:
            return {"damping": bare_nums[0], "frequency": bare_nums[1], "time": bare_nums[2]}

    if mode == "numerical":
        if {"a", "b", "c"} <= set(kv):
            return {
                "a": kv["a"],
                "b": kv["b"],
                "c": kv["c"],
                "lower": kv.get("lower", -10.0),
                "upper": kv.get("upper", 10.0),
            }
        if len(bare_nums) >= 5:
            return {
                "a": bare_nums[0],
                "b": bare_nums[1],
                "c": bare_nums[2],
                "lower": bare_nums[3],
                "upper": bare_nums[4],
            }

    if mode == "optimize":
        if {"target", "time"} <= set(kv):
            return {"target": kv["target"], "time": kv["time"]}
        if len(bare_nums) >= 2:
            return {"target": bare_nums[0], "time": bare_nums[1]}

    if mode in ("bootstrap", "eda"):
        if "x" in lists:
            out: dict[str, Any] = {"x": lists["x"]}
            if mode == "eda" and "bins" in kv:
                out["bins"] = int(kv["bins"])
            return out
        if len(bare_nums) >= 2:
            return {"x": bare_nums, "bins": 6} if mode == "eda" else {"x": bare_nums}

    if mode == "timeseries":
        if "y" in lists:
            return {"y": lists["y"], "window": int(kv.get("window", 3))}
        if len(bare_nums) >= 3:
            return {"y": bare_nums, "window": 3}

    if mode == "statistics":
        if "a" in lists and "b" in lists:
            return {"a": lists["a"], "b": lists["b"]}
        groups = re.findall(r"\[([^\]]+)\]", text)
        if len(groups) >= 2:
            return {"a": _num_list(groups[0]), "b": _num_list(groups[1])}

    if mode in ("correlation", "regression", "equation", "ml"):
        if "x" in lists and "y" in lists:
            return {"x": lists["x"], "y": lists["y"]}
        groups = re.findall(r"\[([^\]]+)\]", text)
        if len(groups) >= 2:
            return {"x": _num_list(groups[0]), "y": _num_list(groups[1])}

    if mode == "anova":
        groups = re.findall(r"\[([^\]]+)\]", text)
        if len(groups) >= 2:
            return {"groups": [_num_list(g) for g in groups]}

    if mode == "network":
        # Support arrow chains like "Sunlight -> Solar Panels -> Electricity" or lines "A -> B"
        edges: list[list[str]] = []
        for line in text.splitlines():
            line_clean = line.strip()
            if not line_clean:
                continue
            parts = [p.strip() for p in re.split(r"\s*(?:->|→|,)\s*", line_clean) if p.strip()]
            for i in range(len(parts) - 1):
                edges.append([parts[i], parts[i + 1]])
        if edges:
            return {"edges": edges}

    raise ValueError(
        f"Could not parse input for '{mode}'. Use JSON, key=value pairs (e.g. mean=0 sd=1 threshold=1), or pick a sample preset."
    )
