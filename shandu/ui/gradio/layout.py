from __future__ import annotations

from typing import Any

import gradio as gr

from ...contracts import DEPTH_PRESETS
from ...services.report import list_recent_reports
from .actions import (
    check_idle,
    check_options,
    continue_action,
    library_samples,
    load_settings,
    masthead_html,
    open_linked,
    open_report,
    refresh_library,
    run_action,
    save_action,
    stop_action,
)
from .settings import (
    load_defaults,
    resolved_depth_policy,
    resolved_detail_level,
)

# Gradio cuts an example at 60 characters.
EXAMPLES = [
    "Do microplastics cross the blood-brain barrier?",
    "Playwright, Selenium or Puppeteer in 2026?",
    "How will Balkan labor markets shift by 2035?",
]
DEPTH_CHOICES = [
    ("Saved settings", "settings"),
    *(
        (
            f"{name.capitalize()}: {preset['max_iterations']} "
            f"round{'' if preset['max_iterations'] == 1 else 's'}",
            name,
        )
        for name, preset in DEPTH_PRESETS.items()
    ),
]
RESEARCHER_CHOICES = [
    ("Pipeline: faster, cheaper", "pipeline"),
    ("Agentic: follows links, slower", "agentic"),
]
LENGTH_CHOICES = [
    ("Saved settings", "settings"),
    ("Fit the evidence", "auto"),
    ("Up to 1,200 words", "concise"),
    ("Up to 2,200 words", "standard"),
    ("Up to 3,600 words", "high"),
]
OPTIONS_NOTE = (
    "These count for this question only and win over Settings. The budget ends the research; "
    "writing and checking the report come after, so the total can end a little higher."
)
# The clock runs in the browser, since the server speaks only when something happens.
_ON_LOAD_JS = """
() => {
  // A citation's jump changes the address too, but not the run it names.
  window.shanduAddress = location.search;
  window.addEventListener("popstate", () => {
    if (location.search !== window.shanduAddress) location.reload();
  });
  // Gradio fits a box to its text as it is typed, not when the window or the font changes.
  const fit = () => document.querySelectorAll("textarea").forEach(
    (box) => box.dispatchEvent(new Event("input"))
  );
  window.addEventListener("resize", fit);
  document.fonts.addEventListener("loadingdone", fit);
  // Gradio answers any key in a dropdown by filtering its list to the current
  // choice, which hides the others and opens a list that Tab has just closed.
  const dropdownKey = (event) => {
    const input = event.target;
    event.stopPropagation();
    if (event.key === "Enter" || event.key === "Escape") input.blur();
    const step = {ArrowDown: 1, ArrowUp: -1}[event.key];
    if (!step) return;
    event.preventDefault();
    const choices = [...document.querySelectorAll("ul.options li")];
    const chosen = choices.findIndex((choice) => choice.ariaSelected === "true");
    choices[chosen + step]?.dispatchEvent(new MouseEvent("mousedown", {bubbles: true}));
    // Choosing closes the list; focus opens it again.
    input.focus();
  };
  window.addEventListener("keydown", (event) => {
    if (event.target.role === "listbox") {
      dropdownKey(event);
    } else if (event.key === "Escape") {
      document.querySelector(".shandu-settings.open .toggle-button")?.click();
    } else if (event.key === "Enter" && event.target.matches(".shandu-library tr")) {
      event.target.click();
    }
  }, {capture: true});
  // What Gradio leaves out for a keyboard or a screen reader.
  const describe = () => {
    document.querySelector(".shandu-settings .toggle-button")?.setAttribute("aria-label", "Settings");
    document.querySelectorAll(".label-wrap").forEach((toggle) =>
      toggle.setAttribute("aria-expanded", toggle.classList.contains("open"))
    );
    document.querySelectorAll(".shandu-library tbody tr").forEach((row) => row.tabIndex = 0);
  };
  const tick = () => document.querySelectorAll("time[data-started]").forEach((clock) => {
    const seconds = Math.max(0, Math.floor(Date.now() / 1000 - clock.dataset.started));
    const text = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    // Writing the same text again would wake the observer below forever.
    if (clock.textContent !== text) clock.textContent = text;
  });
  setInterval(() => { tick(); describe(); }, 1000);
  new MutationObserver(() => { tick(); describe(); }).observe(document.body, {childList: true, subtree: true});
}
"""
# Runs in the browser before the run starts and hands the inputs on. A Gradio
# update cannot close an accordion the user opened, so Options fold with a click.
_START_RUN_JS = """
(...values) => {
  document.querySelector(".shandu-options button.label-wrap.open")?.click();
  document.title = "Researching · Shandu";
  window.scrollTo({top: 0});
  return values;
}
"""
# Each report gets an address, so Back returns from it and a reload keeps it.
_SHOW_REPORT_JS = """
(run) => {
  if (document.querySelector(".shandu-progress.is-running")) {
    return;
  }
  const title = document.querySelector(".shandu-heading h1");
  document.title = title ? `${title.textContent} · Shandu` : "Shandu";
  if (run && location.search !== `?run=${run}`) {
    history.pushState(null, "", `?run=${run}`);
    window.shanduAddress = location.search;
  }
  window.scrollTo({top: 0});
}
"""


def build_gui() -> gr.Blocks:
    defaults = load_defaults()

    with gr.Blocks(
        title="Shandu",
        fill_width=True,
    ) as demo:
        with gr.Sidebar(
            label="Settings",
            open=False,
            position="right",
            width=340,
            elem_classes=["shandu-settings"],
        ) as settings_panel:
            gr.HTML("<h3>Settings</h3>", elem_classes=["shandu-plain"])
            gr.Markdown("Runs use these once they are saved.", elem_classes=["shandu-note"])
            model = gr.Textbox(label="Model", value=defaults.model)
            api_key_value = gr.Textbox(
                label="API key",
                type="password",
                info="Saved in ~/.shandu/config.json on this computer. Blank keeps "
                "the saved key for the same provider.",
            )
            detail_level = gr.Dropdown(
                filterable=False,
                choices=LENGTH_CHOICES[1:],
                value=resolved_detail_level(defaults.detail_level),
                label="Report length",
            )
            max_iterations = gr.Slider(
                1, 8, value=defaults.max_iterations, step=1, label="Rounds of research", buttons=[]
            )
            parallelism = gr.Slider(
                1, 8, value=defaults.parallelism, step=1, label="Subagents at once", buttons=[]
            )
            with gr.Accordion("Advanced", open=False):
                depth_policy = gr.Dropdown(
                    filterable=False,
                    choices=[
                        ("When every part is settled", "adaptive"),
                        ("When the lead agent says so", "fixed"),
                    ],
                    value=resolved_depth_policy(defaults.depth_policy),
                    label="Stop before the last round",
                    info="A part is settled once two independent, credible sites answer it. "
                    "Research also stops when a round adds nothing.",
                )
                max_results_per_query = gr.Slider(
                    1, 20, value=defaults.max_results_per_query, step=1, label="Results per search", buttons=[]
                )
                max_pages_per_task = gr.Slider(
                    1, 10, value=defaults.max_pages_per_task, step=1, label="Pages per subagent", buttons=[]
                )
                temperature = gr.Slider(
                    0.0, 2.0, value=defaults.temperature, step=0.05, label="Temperature", buttons=[]
                )
                max_tokens = gr.Number(
                    value=defaults.max_tokens, label="Max tokens", precision=0
                )
            save_button = gr.Button("Save", variant="secondary")
            save_message = gr.Markdown("", elem_classes=["shandu-note"])

        masthead = gr.HTML(masthead_html(defaults.model), elem_classes=["shandu-plain"])

        with gr.Column(elem_classes=["shandu-ask"]):
            gr.HTML("<h1>What do you want to know?</h1>", elem_classes=["shandu-plain"])
            with gr.Column(elem_classes=["shandu-composer"]):
                query = gr.Textbox(
                    label="Research question",
                    show_label=False,
                    lines=2,
                    placeholder="Ask something specific. A cited report takes a few minutes.",
                    elem_classes=["shandu-question"],
                )
                with gr.Row(elem_classes=["shandu-actions"]):
                    run_button = gr.Button("Research", variant="primary")
                with gr.Accordion("Options", open=False, elem_classes=["shandu-options"]):
                    with gr.Row(elem_classes=["shandu-option-row"]):
                        depth = gr.Dropdown(
                            filterable=False,
                            choices=DEPTH_CHOICES,
                            value="settings",
                            label="Depth",
                        )
                        researcher = gr.Dropdown(
                            filterable=False,
                            choices=RESEARCHER_CHOICES, value="pipeline", label="Researcher"
                        )
                        length = gr.Dropdown(
                            filterable=False,
                            choices=LENGTH_CHOICES, value="settings", label="Report length"
                        )
                        max_cost = gr.Textbox(label="Research budget (USD)", placeholder="No limit")
                    with gr.Row(elem_classes=["shandu-option-row", "shandu-option-row-3"]):
                        include_sites = gr.Textbox(
                            label="Only these sites", placeholder="nature.com, who.int"
                        )
                        exclude_sites = gr.Textbox(
                            label="Skip these sites", placeholder="example.com"
                        )
                        since = gr.Textbox(label="Pages dated since", placeholder="YYYY-MM-DD")
                    audit = gr.Checkbox(value=True, label="Check every citation against its sources")
                    gr.Markdown(OPTIONS_NOTE, elem_classes=["shandu-note"])
            gr.Examples(
                examples=EXAMPLES,
                inputs=query,
                label="",
                elem_id="shandu-examples",
            )

        with gr.Column(elem_classes=["shandu-run"]):
            progress = gr.HTML("", elem_classes=["shandu-plain"])
            stop_button = gr.Button("Stop", variant="secondary", visible=False)
            continue_button = gr.Button("Continue this run", variant="secondary", visible=False)

        with gr.Row(elem_classes=["shandu-reading"]):
            with gr.Column(elem_classes=["shandu-rail"]):
                contents = gr.HTML("", elem_classes=["shandu-plain"])
                download_report = gr.DownloadButton(
                    "Download markdown", visible=False, elem_classes=["shandu-download"]
                )
            with gr.Column(elem_classes=["shandu-report"]):
                heading = gr.HTML("", elem_classes=["shandu-plain"])
                report = gr.Markdown("", elem_classes=["shandu-prose"])

        with gr.Accordion(
            "Details", open=False, visible=False, elem_classes=["shandu-details"]
        ) as details_panel:
            details = gr.HTML("", elem_classes=["shandu-plain"])
        # Holds the run's id for Continue. A gr.State would turn on Gradio's
        # heartbeat streams, and this page opens enough of them to fill the
        # browser's six connections per host, which stalls every request after.
        run_id = gr.Textbox("", visible=False)

        recent = list_recent_reports()
        # Each sample carries its run id in a hidden last column.
        library = gr.Dataset(
            label="Recent questions",
            components=[
                gr.Textbox(visible=False),
                gr.Textbox(visible=False),
                gr.Textbox(visible=False),
                gr.Textbox(visible=False),
            ],
            samples=library_samples(recent),
            samples_per_page=8,
            type="values",
            visible=bool(recent),
            elem_classes=["shandu-library"],
        )

        config_inputs: list[Any] = [
            model,
            api_key_value,
            temperature,
            max_tokens,
            max_iterations,
            parallelism,
            detail_level,
            depth_policy,
            max_results_per_query,
            max_pages_per_task,
        ]

        settings_outputs = [
            model,
            api_key_value,
            temperature,
            max_tokens,
            max_iterations,
            parallelism,
            detail_level,
            depth_policy,
            max_results_per_query,
            max_pages_per_task,
            masthead,
        ]

        save_button.click(
            fn=save_action,
            inputs=config_inputs,
            outputs=[save_message, *settings_outputs],
        )
        # The page is built once per process, so each visit reads the settings
        # saved since, as does opening the panel, for those saved in another tab.
        demo.load(fn=load_settings, outputs=settings_outputs)
        settings_panel.expand(fn=load_settings, outputs=settings_outputs)
        demo.load(fn=None, js=_ON_LOAD_JS)

        option_inputs: list[Any] = [
            depth,
            researcher,
            length,
            max_cost,
            audit,
            include_sites,
            exclude_sites,
            since,
        ]

        run_outputs = [
            progress,
            heading,
            contents,
            report,
            details,
            run_id,
            download_report,
            details_panel,
            stop_button,
            continue_button,
        ]

        # Checking the options first shows a mistake as a message, where it
        # is seen wherever the page is scrolled, without starting a run.
        checked = gr.on(
            triggers=[run_button.click, query.submit],
            fn=check_options,
            inputs=[query] + option_inputs,
        )
        run_event = checked.success(
            fn=run_action,
            js=_START_RUN_JS,
            inputs=[query] + option_inputs,
            outputs=run_outputs,
            concurrency_id="shandu_runtime",
            concurrency_limit=1,
        )
        run_event.then(fn=refresh_library, outputs=[library]).then(
            fn=None, js=_SHOW_REPORT_JS, inputs=[run_id]
        )
        demo.load(fn=refresh_library, outputs=[library])
        demo.load(fn=open_linked, outputs=run_outputs)
        stop_button.click(fn=stop_action, queue=False)
        continue_button.click(fn=check_idle).success(
            fn=continue_action,
            js=_START_RUN_JS,
            inputs=[run_id],
            outputs=run_outputs,
            concurrency_id="shandu_runtime",
            concurrency_limit=1,
        ).then(fn=refresh_library, outputs=[library]).then(
            fn=None, js=_SHOW_REPORT_JS, inputs=[run_id]
        )
        library.click(
            fn=open_report,
            inputs=[library],
            outputs=run_outputs,
        ).then(fn=None, js=_SHOW_REPORT_JS, inputs=[run_id])

    demo.queue(default_concurrency_limit=1, max_size=12)
    return demo
