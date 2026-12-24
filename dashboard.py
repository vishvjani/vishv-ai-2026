# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV LIVE DASHBOARD — Rich TUI Agent Monitor                 ║
# ║   Run: python dashboard.py                                      ║
# ║   Press Ctrl+C to exit                                          ║
# ╚══════════════════════════════════════════════════════════════════╝

import time
import datetime

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.layout import Layout
    from rich.live import Live
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Install rich: pip install rich>=13.7.0")

from vishv_metrics import VishvMetrics

console = Console() if RICH_AVAILABLE else None
metrics = VishvMetrics()


# ── Panel builders ────────────────────────────────────────────────
def make_stats_panel() -> "Panel":
    today    = metrics.get_today_stats()
    all_time = metrics.get_all_time_stats()
    session  = metrics.get_session_stats()

    table = Table(box=box.SIMPLE, show_header=True, padding=(0, 2))
    table.add_column("Metric",      style="bold cyan",  width=22)
    table.add_column("Today",       justify="right",    width=14)
    table.add_column("Session",     justify="right",    width=14)
    table.add_column("All Time",    justify="right",    width=14)

    sess_tok = session["session_tokens"]["input"] + session["session_tokens"]["output"]

    table.add_row("API Calls",
                  str(today["calls"]),
                  str(session["session_calls"]),
                  str(all_time["total_calls"]))
    table.add_row("Tokens Used",
                  f"{today['total_tokens']:,}",
                  f"{sess_tok:,}",
                  f"{all_time['total_tokens']:,}")
    table.add_row("Cost (USD)",
                  f"${today['cost_usd']:.4f}",
                  f"${session['session_cost_usd']:.4f}",
                  f"${all_time['total_cost_usd']:.4f}")
    table.add_row("Avg Response",
                  f"{today['avg_response_ms']}ms", "—", "—")

    return Panel(table, title="[bold green]VISHV Metrics", border_style="green")


def make_tools_panel() -> "Panel":
    today = metrics.get_today_stats()
    tools = today.get("tool_calls", {})

    if not tools:
        return Panel(
            "[dim]No tool calls today[/dim]",
            title="[bold yellow]Tool Usage", border_style="yellow"
        )

    table = Table(box=box.SIMPLE, show_header=True)
    table.add_column("Tool",       style="cyan")
    table.add_column("Calls Today", justify="right")

    for tool, count in sorted(tools.items(), key=lambda x: -x[1]):
        table.add_row(tool, str(count))

    return Panel(table, title="[bold yellow]Tool Usage Today", border_style="yellow")


def make_status_panel() -> "Panel":
    now     = datetime.datetime.now().strftime("%H:%M:%S")
    session = metrics.get_session_stats()

    lines = [
        "[bold green]● VISHV Agent Active[/bold green]",
        f"  Time: {now}",
        f"  Session: {session['session_duration_min']} min",
        f"  Calls this session: {session['session_calls']}",
        "",
        "[bold cyan]Recent Tool Calls:[/bold cyan]",
    ]

    recent = session.get("tool_calls", [])[-5:]
    for tc in recent:
        status = "[green]✓[/green]" if tc["success"] else "[red]✗[/red]"
        lines.append(f"  {status} {tc['tool']} ({tc['time_ms']}ms)")
    if not recent:
        lines.append("  [dim]None yet[/dim]")

    return Panel("\n".join(lines), title="[bold blue]System Status", border_style="blue")


def _cost_badge(cost: float) -> str:
    if cost > 1.0:
        return f"[bold red]⚠ HIGH COST: ${cost:.2f} today![/bold red]"
    if cost > 0.5:
        return f"[bold yellow]⚡ ${cost:.2f} today[/bold yellow]"
    return f"[dim green]✓ ${cost:.4f} today (low)[/dim green]"


# ── Live dashboard ────────────────────────────────────────────────
def run_dashboard(refresh_seconds: int = 3):
    """Auto-refreshing Rich TUI dashboard."""
    if not RICH_AVAILABLE:
        print("rich not installed — run: pip install rich>=13.7.0")
        return

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(name="stats"),
        Layout(name="right"),
    )
    layout["right"].split_column(
        Layout(name="tools"),
        Layout(name="status"),
    )

    with Live(layout, refresh_per_second=1, screen=True) as _live:
        while True:
            today = metrics.get_today_stats()

            layout["header"].update(Panel(
                f"[bold white]VISHV AI Dashboard[/bold white]  |  "
                f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
                f"{_cost_badge(today['cost_usd'])}",
                style="bold",
            ))
            layout["stats"].update(make_stats_panel())
            layout["tools"].update(make_tools_panel())
            layout["status"].update(make_status_panel())
            layout["footer"].update(Panel(
                "[dim]Press Ctrl+C to exit  |  Auto-refresh every 3s  |  "
                "VISHV Agent Monitoring v2026[/dim]"
            ))

            time.sleep(refresh_seconds)


# ── One-time quick status (use inside main loop) ──────────────────
def quick_status():
    """Print a compact one-line status — call from ai.py main loop."""
    today   = metrics.get_today_stats()
    session = metrics.get_session_stats()

    if RICH_AVAILABLE and console:
        console.print(f"\n[cyan]━━━ VISHV Status ━━━[/cyan]")
        console.print(
            f"  Session: {session['session_calls']} calls | "
            f"${session['session_cost_usd']:.4f} | "
            f"{session['session_duration_min']}min"
        )
        console.print(
            f"  Today:   {today['calls']} calls | "
            f"${today['cost_usd']:.4f} | "
            f"{today['total_tokens']:,} tokens"
        )
        console.print(f"[cyan]━━━━━━━━━━━━━━━━━━━[/cyan]\n")
    else:
        print(f"\n--- VISHV Status ---")
        print(f"  Session: {session['session_calls']} calls | ${session['session_cost_usd']:.4f}")
        print(f"  Today:   {today['calls']} calls | ${today['cost_usd']:.4f}")
        print(f"--------------------\n")


if __name__ == "__main__":
    run_dashboard()
