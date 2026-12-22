"""The commands that set Shandu up: info, configure, and gui."""

from __future__ import annotations

import errno

import click
from rich.markup import escape
from rich.text import Text

from .. import __version__
from ..config import config, has_known_provider
from ..runtime.models import key_variables, missing_key_variable
from .app import cli
from .console import bound, console, count_range, missing_key_notice, ui


@cli.command()
def info() -> None:
    """Show the model, key status, and storage in use."""
    model = config.get("api", "model")
    variables = " or ".join(key_variables(model))
    if not variables:
        key: str | Text = "managed by the provider"
    elif missing_key_variable(model):
        key = Text(f"not set ({variables})", "danger")
    else:
        key = Text("set", "ok")
    role_models = config.get("api", "models")
    rows = [
        ("version", __version__),
        ("model", model),
        *((f"model ({role})", model) for role, model in sorted(role_models.items())),
        ("temperature", config.get("api", "temperature")),
        ("max tokens", config.get("api", "max_tokens")),
        ("API key", key),
        ("search backend", config.get("search", "backend")),
        ("storage dir", config.storage_dir),
        ("default iterations", config.get("orchestration", "max_iterations")),
        ("default subagents", config.get("orchestration", "parallelism")),
    ]
    console.print(
        ui.key_values(
            "Configuration",
            [(label, value if isinstance(value, Text) else str(value)) for label, value in rows],
        )
    )


def _model_name(value: str) -> str:
    model = value.strip()
    if not has_known_provider(model):
        raise click.BadParameter("write it as provider:model, like openai:gpt-5.")
    return model


@cli.command()
def configure() -> None:
    """Choose the model, save its API key, and set run defaults."""
    model = click.prompt(
        "Default model (provider:model)",
        default=config.get("api", "model"),
        value_proc=_model_name,
    )
    config.set_model(model)
    variables = " or ".join(key_variables(model))
    if variables:
        if missing_key_variable(model) is None:
            console.print("[muted]A key is set already. Leave this empty to keep it.[/]")
        api_key = click.prompt(
            f"API key (empty to use {variables})", default="", show_default=False, hide_input=True
        ).strip()
        if api_key:
            config.set_model(model, api_key)
    temperature = click.prompt(
        "Temperature",
        default=min(config.get("api", "temperature"), 2.0),
        type=click.FloatRange(0.0, 2.0),
    )
    max_tokens = click.prompt(
        "Max tokens",
        default=config.get("api", "max_tokens"),
        type=click.IntRange(min=1),
    )
    max_iterations = click.prompt(
        "Default max iterations",
        default=min(config.get("orchestration", "max_iterations"), bound("max_iterations", "le")),
        type=count_range("max_iterations"),
    )
    parallelism = click.prompt(
        "Default subagents",
        default=min(config.get("orchestration", "parallelism"), bound("parallelism", "le")),
        type=count_range("parallelism"),
    )

    config.set("api", "temperature", temperature)
    config.set("api", "max_tokens", max_tokens)
    config.set("orchestration", "max_iterations", max_iterations)
    config.set("orchestration", "parallelism", parallelism)
    config.save()
    console.print(ui.success("Configuration saved."))
    notice = missing_key_notice()
    if notice is not None:
        console.print(notice)


@cli.command("gui")
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on.")
@click.option(
    "--port",
    default=7860,
    type=click.IntRange(1, 65535),
    show_default=True,
    help="Port to listen on.",
)
@click.option("--share", is_flag=True, help="Create a public gradio share URL.")
@click.option("--auth", default=None, help="Basic auth credentials as user:pass.")
@click.option(
    "--browser/--no-browser", default=False, show_default=True, help="Open the GUI in a browser tab."
)
def gui_command(host: str, port: int, share: bool, auth: str | None, browser: bool) -> None:
    """Open the web GUI."""
    credentials = _parse_gui_auth(auth)
    if share and credentials is None:
        raise click.ClickException("--share requires --auth user:pass.")
    if credentials is None and host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            ui.warning(f"GUI on {host} without --auth is open to the network.")
        )

    try:
        from ..ui.gradio_app import launch_gui
    except Exception as exc:
        raise click.ClickException(f"Failed to initialize GUI: {exc}") from None

    display_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    console.print(f"[brand]Launching Shandu GUI[/] [muted]http://{escape(display_host)}:{port}[/]")
    try:
        launch_gui(host=host, port=port, share=share, inbrowser=browser, auth=credentials)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from None
    except Exception as exc:
        if isinstance(exc, OSError) and (
            exc.errno == errno.EADDRINUSE or "empty port" in str(exc)
        ):
            next_port = port + 1 if port < 65535 else port - 1
            raise click.ClickException(
                f"Port {port} is in use. Shandu may already be running at http://{display_host}:{port}. "
                f"Use `shandu gui --port {next_port}`."
            ) from None
        raise click.ClickException(f"GUI runtime error: {exc}") from None


def _parse_gui_auth(value: str | None) -> tuple[str, str] | None:
    if value is None:
        return None
    user, separator, password = value.partition(":")
    if not separator or not user.strip() or not password.strip():
        raise click.ClickException("--auth must be user:pass.")
    return user, password
