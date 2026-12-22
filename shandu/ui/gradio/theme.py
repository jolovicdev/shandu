from __future__ import annotations

from pathlib import Path

import gradio as gr

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600&family=Literata:opsz,wght@7..72,400;7..72,600&display=swap">
"""

# Each color in light and dark.
_COLORS = {
    "page": ("#fcfdfe", "#10151d"),
    "sheet": ("#ffffff", "#171e29"),
    "tint": ("#f2f5f9", "#1c2532"),
    "ink": ("#18212f", "#e8ecf3"),
    "ink-2": ("#3d495b", "#bfc8d6"),
    "ink-3": ("#667386", "#8b97a9"),
    "line": ("#e2e8ef", "#29323f"),
    "accent": ("#1d4f91", "#8fb4ea"),
    "button": ("#1c3f70", "#2f5f9f"),
    "live": ("#c6363c", "#e0666b"),
    "error": ("#b02a30", "#f0888d"),
}


def build_theme() -> gr.Theme:
    colors = {
        "body_background_fill": "page",
        "body_text_color": "ink",
        "body_text_color_subdued": "ink-3",
        "background_fill_primary": "page",
        "background_fill_secondary": "tint",
        "border_color_primary": "line",
        "border_color_accent": "accent",
        "color_accent": "accent",
        "color_accent_soft": "tint",
        "slider_color": "accent",
        "block_background_fill": "page",
        "block_label_text_color": "ink-3",
        "block_info_text_color": "ink-3",
        "block_title_text_color": "ink-2",
        "panel_background_fill": "page",
        "input_background_fill": "sheet",
        "input_background_fill_focus": "sheet",
        "input_border_color": "line",
        "input_border_color_focus": "accent",
        "input_placeholder_color": "ink-3",
        "button_primary_background_fill": "button",
        "button_primary_background_fill_hover": "accent",
        "button_primary_border_color": "button",
        "button_secondary_background_fill": "page",
        "button_secondary_background_fill_hover": "tint",
        "button_secondary_border_color": "line",
        "button_secondary_text_color": "ink-2",
        "table_border_color": "line",
        "table_even_background_fill": "page",
        "table_odd_background_fill": "page",
        "table_text_color": "ink-2",
        "accordion_text_color": "ink-2",
    }
    # The variables switch with the mode, so both modes name the same one.
    # "color_accent" has no dark setting.
    names = {name: f"var(--{color})" for name, color in colors.items()}
    settings = {
        **names,
        **{f"{name}_dark": value for name, value in names.items() if name != "color_accent"},
        "button_primary_text_color": "#ffffff",
        "button_primary_text_color_dark": "#ffffff",
        "block_border_width": "0px",
        "block_label_background_fill": "transparent",
        "block_label_background_fill_dark": "transparent",
        "block_padding": "0px",
        "block_shadow": "none",
        "block_shadow_dark": "none",
        "block_title_text_weight": "500",
        "panel_border_width": "0px",
        "input_border_width": "1px",
        "input_shadow": "none",
        "input_shadow_focus": "none",
        "input_radius": "8px",
        "button_large_radius": "8px",
        "button_small_radius": "8px",
    }
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=("Hanken Grotesk", "system-ui", "sans-serif"),
        font_mono=("ui-monospace", "SFMono-Regular", "Menlo", "monospace"),
        radius_size=gr.themes.sizes.radius_sm,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
    ).set(**settings)


def _variables(mode: int) -> str:
    return "".join(f"--{name}: {pair[mode]}; " for name, pair in _COLORS.items())


# In the order the rules must have: the media queries override what is before them.
_STYLESHEETS = ("frame", "ask", "run", "report", "details", "settings", "small_screens")
CSS = "\n".join(
    [
        f":root {{ {_variables(0)} }}\nbody.dark, .dark {{ {_variables(1)} }}",
        *(
            (Path(__file__).parent / "css" / f"{name}.css").read_text(encoding="utf-8")
            for name in _STYLESHEETS
        ),
    ]
)
