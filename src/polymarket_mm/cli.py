"""Command line entry point: scan, record, report, dashboard and the phase 3 oracle.

Read-only by design.
"""

import asyncio
import sys
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from polymarket_mm.analytics.report import (
    build_report,
    export_csv,
    export_json,
    max_snapshot_gap_ms,
    render_report,
)
from polymarket_mm.client import PolymarketClient
from polymarket_mm.config import Settings
from polymarket_mm.logs import setup_logging
from polymarket_mm.recorder.service import run_recorder
from polymarket_mm.scanner.selection import MarketSelectionError, resolve_markets
from polymarket_mm.scanner.service import render_scan, run_scan, save_scan
from polymarket_mm.simulator.config import SimConfig
from polymarket_mm.simulator.replay import UnknownMarketError
from polymarket_mm.simulator.report import build_simulation
from polymarket_mm.simulator.report import export_csv as export_sim_csv
from polymarket_mm.simulator.report import export_json as export_sim_json
from polymarket_mm.simulator.report import render_report as render_simulation
from polymarket_mm.storage.db import connect, connect_readonly


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None)
        if isinstance(encoding, str) and encoding.lower().replace("-", "") == "utf8":
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


class _App(typer.Typer):
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        _configure_stdio()
        return super().__call__(*args, **kwargs)


app = _App(no_args_is_help=True, add_completion=False, help=__doc__)
console = Console()


def _settings() -> Settings:
    settings = Settings()
    setup_logging(settings.log_level)
    return settings


@app.command()
def scan(
    top: Annotated[int | None, typer.Option(min=1, help="Rows to print.")] = None,
    include_wide: Annotated[
        bool,
        typer.Option(
            "--include-wide",
            help="Lift the Top N filters on competition, spread and volume.",
        ),
    ] = False,
) -> None:
    """Rank rewarded markets by reward over competing liquidity."""
    settings = _settings()

    async def _run() -> None:
        async with PolymarketClient(settings) as client:
            outcome = await run_scan(settings, client)
        with closing(connect(settings.db_path)) as conn:
            save_scan(conn, outcome)
        console.print(
            render_scan(outcome, top or settings.top_n_markets, settings, include_wide),
            soft_wrap=True,
        )

    asyncio.run(_run())


@app.command()
def record(
    top: Annotated[int | None, typer.Option(min=1, help="Markets from the last scan.")] = None,
    markets: Annotated[
        str | None, typer.Option(help="Comma separated condition ids or market slugs.")
    ] = None,
    include_wide: Annotated[
        bool,
        typer.Option(
            "--include-wide",
            help="Lift the Top N filters. No effect with --markets, which bypasses them.",
        ),
    ] = False,
    duration: Annotated[
        float | None, typer.Option(min=1, help="Stop after this many seconds.")
    ] = None,
) -> None:
    """Record live order books and trades until Ctrl+C."""
    if top is not None and markets:
        raise typer.BadParameter("use --top or --markets, not both")
    settings = _settings()
    wanted = [m.strip() for m in (markets or "").split(",") if m.strip()]

    async def _run() -> None:
        async with PolymarketClient(settings) as client:
            with closing(connect(settings.db_path)) as conn:
                chosen = await resolve_markets(
                    settings,
                    client,
                    conn,
                    top or settings.top_n_markets,
                    wanted,
                    include_wide,
                )
            await run_recorder(settings, client, chosen, duration)

    try:
        asyncio.run(_run())
    except MarketSelectionError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


@app.command()
def report(
    hours: Annotated[float, typer.Option(min=0.01, help="How far back to look.")] = 24,
    capital: Annotated[float | None, typer.Option(min=1, help="Simulated capital, USD.")] = None,
    csv: Annotated[Path | None, typer.Option(help="Write the rows to this CSV file.")] = None,
    json: Annotated[Path | None, typer.Option(help="Write the report to this JSON file.")] = None,
) -> None:
    """Summarise the recorded data and flag Phase 2 candidates."""
    settings = _settings()
    if not settings.db_path.exists():
        console.print(f"[red]No database at {settings.db_path}. Run record first.[/red]")
        raise typer.Exit(1)
    with closing(connect_readonly(settings.db_path)) as conn:
        result = build_report(conn, settings, hours, capital or settings.capital_usd)
    console.print(render_report(result), soft_wrap=True)
    if csv:
        export_csv(result, csv)
    if json:
        export_json(result, json)


@app.command()
def simulate(
    capital: Annotated[float, typer.Option(help="Simulated capital per market, USD.")] = 200,
    hours: Annotated[
        float | None,
        typer.Option(help="How far back to look. Omit to use all recorded data."),
    ] = None,
    market: Annotated[str | None, typer.Option(help="Market condition id or slug.")] = None,
    top: Annotated[int | None, typer.Option(help="Number of recorded markets to simulate.")] = None,
    spread_fraction: Annotated[
        float,
        typer.Option(help="Quote distance as a fraction of max incentive spread."),
    ] = 0.5,
    requote_ticks: Annotated[
        float, typer.Option(help="Midpoint move in ticks that triggers a requote.")
    ] = 1,
    latency_ms: Annotated[
        int, typer.Option(help="Order and cancel latency in milliseconds.")
    ] = 500,
    max_inventory_pct: Annotated[
        float,
        typer.Option(help="Max inventory exposure as a fraction of capital."),
    ] = 0.5,
    min_edge_price: Annotated[
        float,
        typer.Option(help="Stop quoting near 0 and 1 beyond this edge."),
    ] = 0.05,
    queue_capture_ratio: Annotated[
        float,
        typer.Option(help="Share of a trade at our price that fills our order."),
    ] = 0.25,
    inventory_skew: Annotated[
        float, typer.Option(help="Quote skew at full inventory, as a fraction of distance.")
    ] = 0.5,
    max_drawdown_pct: Annotated[
        float, typer.Option(help="Kill switch drawdown as a fraction of capital.")
    ] = 0.10,
    end_buffer_hours: Annotated[
        float, typer.Option(help="Stop quoting this many hours before market end.")
    ] = 24,
    stress: Annotated[
        bool,
        typer.Option(
            "--stress",
            help="Also run latency 2x, competition 2x, and low and high queue capture.",
        ),
    ] = False,
    csv: Annotated[Path | None, typer.Option(help="Write the rows to this CSV file.")] = None,
    json: Annotated[Path | None, typer.Option(help="Write the backtest to this JSON file.")] = None,
) -> None:
    """Run the offline backtest over the recorded database."""
    settings = _settings()
    try:
        config = SimConfig(
            capital=capital,
            hours=hours,
            market=market,
            top=top if top is not None else settings.top_n_markets,
            spread_fraction=spread_fraction,
            requote_ticks=requote_ticks,
            latency_ms=latency_ms,
            max_inventory_pct=max_inventory_pct,
            min_edge_price=min_edge_price,
            queue_capture_ratio=queue_capture_ratio,
            inventory_skew=inventory_skew,
            max_drawdown_pct=max_drawdown_pct,
            end_buffer_hours=end_buffer_hours,
            stress=stress,
            max_snapshot_gap_ms=max_snapshot_gap_ms(settings),
            min_hours_observed=settings.min_hours_observed,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    if not settings.db_path.exists():
        console.print(f"[red]No database at {settings.db_path}. Run record first.[/red]")
        raise typer.Exit(1)
    try:
        with closing(connect_readonly(settings.db_path)) as conn:
            result = build_simulation(conn, settings, config)
    except UnknownMarketError as exc:
        console.print(f"[red]Unknown market: {exc}. Use a condition id or slug.[/red]")
        raise typer.Exit(1) from exc
    console.print(render_simulation(result), soft_wrap=True)
    if csv:
        export_sim_csv(result, csv)
    if json:
        export_sim_json(result, json)


@app.command("oracle-record")
def oracle_record(
    assets: Annotated[
        str, typer.Option(help="Comma separated assets: btc, eth, sol.")
    ] = "btc,eth,sol",
    max_days: Annotated[
        float,
        typer.Option(min=0.01, help="Expiry horizon and default duration, in days."),
    ] = 3,
    db: Annotated[Path | None, typer.Option(help="Oracle database path.")] = None,
    duration_hours: Annotated[
        float | None, typer.Option(min=0.01, help="Stop after this many hours.")
    ] = None,
    strike_band_pct: Annotated[
        float,
        typer.Option(min=0, help="Only record strikes within this percent of spot."),
    ] = 10,
) -> None:
    """Record Binance ticks, Deribit IV and Polymarket crypto markets."""
    from polymarket_mm.oracle.types import parse_assets
    from polymarket_mm.recorder.oracle_service import run_oracle_recorder

    settings = _settings()
    db_path = db or settings.oracle_db_path
    try:
        specs = parse_assets(assets)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    duration_sec = duration_hours * 3600 if duration_hours is not None else max_days * 86400

    async def _run() -> None:
        async with PolymarketClient(settings) as client:
            await run_oracle_recorder(
                settings,
                client,
                assets=specs,
                max_days=max_days,
                duration_sec=duration_sec,
                db_path=db_path,
                strike_band_pct=strike_band_pct,
            )

    asyncio.run(_run())


@app.command("oracle-report")
def oracle_report(
    db: Annotated[Path | None, typer.Option(help="Oracle database path.")] = None,
    out: Annotated[Path | None, typer.Option(help="Write the report to this JSON file.")] = Path(
        "out/oracle_report.json"
    ),
    capital: Annotated[float, typer.Option(min=1, help="Simulated capital, USD.")] = 150,
    hedge: Annotated[
        bool, typer.Option("--hedge/--no-hedge", help="Assume the spot exposure is hedged.")
    ] = False,
    markets: Annotated[
        str | None, typer.Option(help="Comma separated condition ids or slugs.")
    ] = None,
    max_markets: Annotated[
        int | None, typer.Option(min=1, help="Maximum number of markets to report.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Worker processes for market analysis.")] = 4,
) -> None:
    """Compare Polymarket crypto prices with the fair value oracle."""
    settings = _settings()
    db_path = db or settings.oracle_db_path
    if not db_path.exists():
        console.print(f"[red]No database at {db_path}. Run oracle-record first.[/red]")
        raise typer.Exit(1)
    from polymarket_mm.analytics.oracle import (
        OracleReportConfig,
        build_oracle_report,
        export_oracle_json,
        render_oracle_report,
    )

    wanted = [m.strip() for m in (markets or "").split(",") if m.strip()] or None
    config = OracleReportConfig(
        capital=capital,
        hedge=hedge,
        markets=wanted,
        max_markets=max_markets,
        workers=workers,
    )
    with closing(connect_readonly(db_path)) as conn:
        result = build_oracle_report(conn, config)
    console.print(render_oracle_report(result), soft_wrap=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        export_oracle_json(result, out)


@app.command()
def dashboard(
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8000,
    host: Annotated[
        str, typer.Option(help="Interface to bind. Keep the default to stay local only.")
    ] = "127.0.0.1",
) -> None:
    """Serve the local read-only dashboard over the recorded database."""
    # Imported here so scan, record and report do not pay for the web stack.
    import uvicorn

    from polymarket_mm.dashboard.app import create_app, host_policy

    bind_host = host.strip()
    if not bind_host:
        raise typer.BadParameter("host cannot be empty", param_hint="--host")
    listen_host = (
        bind_host[1:-1] if bind_host.startswith("[") and bind_host.endswith("]") else bind_host
    )
    allowed_hosts, allow_ip_literals = host_policy(bind_host)
    settings = _settings()
    local = listen_host in ("127.0.0.1", "localhost", "::1")
    if not local:
        console.print(
            f"[yellow]Listening on {listen_host}: the dashboard has no login, so anyone who can "
            "reach this port can read it.[/yellow]"
        )
    display_host = f"[{listen_host}]" if ":" in listen_host else listen_host
    console.print(
        f"Dashboard at [bold]http://{display_host}:{port}[/bold]  "
        f"database {settings.db_path} (read-only)  Ctrl+C stops it"
    )
    uvicorn.run(
        create_app(
            settings,
            allowed_hosts=allowed_hosts,
            allow_ip_literals=allow_ip_literals,
        ),
        host=listen_host,
        port=port,
        log_level="warning",
    )


@app.command("oracle-live")
def oracle_live(
    db: Annotated[Path | None, typer.Option(help="Oracle database path.")] = None,
    log: Annotated[Path | None, typer.Option(help="Recorder JSON log path.")] = None,
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8001,
    host: Annotated[
        str, typer.Option(help="Interface to bind. Keep the default to stay local only.")
    ] = "127.0.0.1",
    capital: Annotated[
        float, typer.Option(min=1, help="Simulated capital for the money panel, USD.")
    ] = 200.0,
    money_workers: Annotated[
        int, typer.Option(min=1, help="Worker processes for money calculations.")
    ] = 2,
    money_interval_sec: Annotated[
        float,
        typer.Option(min=30, help="Seconds to wait after a money cycle before the next one."),
    ] = 600.0,
) -> None:
    """Serve the read-only live dashboard of the oracle recorder."""
    # Imported here so the other commands do not pay for the web stack.
    import uvicorn

    from polymarket_mm.dashboard.app import host_policy
    from polymarket_mm.dashboard.live_app import create_live_app

    bind_host = host.strip()
    if not bind_host:
        raise typer.BadParameter("host cannot be empty", param_hint="--host")
    listen_host = (
        bind_host[1:-1] if bind_host.startswith("[") and bind_host.endswith("]") else bind_host
    )
    allowed_hosts, allow_ip_literals = host_policy(bind_host)
    settings = _settings()
    db_path = db or settings.oracle_db_path
    log_path = log or (db_path.parent / "oracle-record.log")
    local = listen_host in ("127.0.0.1", "localhost", "::1")
    if not local:
        console.print(
            f"[yellow]Listening on {listen_host}: the live dashboard has no login, so anyone "
            "who can reach this port can read it.[/yellow]"
        )
    display_host = f"[{listen_host}]" if ":" in listen_host else listen_host
    console.print(
        f"Live dashboard at [bold]http://{display_host}:{port}[/bold]  "
        f"database {db_path} (read-only)  capital {capital:g} USD  Ctrl+C stops it"
    )
    uvicorn.run(
        create_live_app(
            db_path,
            log_path=log_path,
            allowed_hosts=allowed_hosts,
            allow_ip_literals=allow_ip_literals,
            capital=capital,
            money_workers=money_workers,
            money_interval_sec=money_interval_sec,
        ),
        host=listen_host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=2,
    )


if __name__ == "__main__":
    app()
