"""One module per results tab, each with a render() function. app/results.py
calls them as tabs.<module>.render(...), never through bare module names: the
results fragment has locals (e.g. `predictive`) that would shadow them."""
from app.tabs import (
    bottlenecks, business, conformance, funnel, loops, predictive, process_maps, segments,
    sessions, variants,
)

__all__ = [
    "bottlenecks", "business", "conformance", "funnel", "loops", "predictive", "process_maps",
    "segments", "sessions", "variants",
]
