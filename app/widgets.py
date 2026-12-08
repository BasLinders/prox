"""Small Streamlit widgets shared by several parts of the app."""
import os

import streamlit as st


def svg_download_button(png_path: str, label: str = "Download High-Res (SVG)", key: str | None = None) -> None:
    """Offers the SVG sibling of a process-map PNG for download, if it was
    generated alongside it. SVG is vector, so it stays legible at any zoom
    or print size, unlike the fixed-resolution PNG used for on-screen display."""
    svg_path = os.path.splitext(png_path)[0] + ".svg"
    if os.path.exists(svg_path):
        with open(svg_path, "rb") as f:
            st.download_button(
                label,
                data=f.read(),
                file_name=os.path.basename(svg_path),
                mime="image/svg+xml",
                key=key,
            )
