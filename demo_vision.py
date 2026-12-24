# -*- coding: utf-8 -*-
import sys
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import os, base64, pyautogui
from dotenv import load_dotenv
load_dotenv(override=True)

try:
    from rich.console import Console
    from rich.panel import Panel
    console = Console()
    RICH = True
except ImportError:
    RICH = False

from groq import Groq

MEMORY_DIR = os.path.join(os.path.expanduser("~/Documents"), "vishv_memory")
os.makedirs(MEMORY_DIR, exist_ok=True)

VISION_MODEL = 'meta-llama/llama-4-scout-17b-16e-instruct'
groq_client  = Groq(api_key=os.getenv('GROQ_API_KEY'))

def screenshot_and_analyze(question: str) -> str:
    if RICH:
        console.print(f"\n[bold cyan]VISHV VISION[/bold cyan] [dim]Taking screenshot...[/dim]")
    else:
        print("\nVISHV VISION: Taking screenshot...")

    img = pyautogui.screenshot()
    tmp = os.path.join(MEMORY_DIR, "tmp_screenshot.png")
    img.save(tmp)

    if RICH:
        console.print(f"[dim]  Screenshot saved: {tmp}[/dim]")
        console.print(f"[dim]  Sending to {VISION_MODEL}...[/dim]")
    else:
        print(f"  Screenshot saved: {tmp}")
        print(f"  Sending to {VISION_MODEL}...")

    with open(tmp, 'rb') as f:
        img_b64 = base64.b64encode(f.read()).decode('utf-8')

    resp = groq_client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + img_b64}},
                {'type': 'text', 'text': question}
            ]
        }],
        max_tokens=1000
    )
    return resp.choices[0].message.content


# ── Run the demo ──────────────────────────────────────────────────
question = "screenshot and analyze what's on screen"

if RICH:
    console.print(Panel.fit(
        "[bold purple]VISHV AGENT[/bold purple] [dim]— Vision Demo[/dim]\n"
        "[dim]Llama 4 Scout Vision · Screen Analysis[/dim]",
        border_style="purple"
    ))
    console.print(f"\n[bold cyan]You:[/bold cyan] {question}\n")
else:
    print("=" * 60)
    print("  VISHV AGENT — Vision Demo")
    print("=" * 60)
    print(f"\nYou: {question}\n")

result = screenshot_and_analyze(
    "What's on the screen right now? Describe everything you see in detail — "
    "open windows, code, text, UI elements, colors, layout. Be thorough."
)

if RICH:
    console.print(Panel(
        result,
        title="[bold green]VISHV — Screen Vision Analysis[/bold green]",
        border_style="green"
    ))
else:
    print("\nVISHV:\n")
    print(result)
    print("\n" + "=" * 60)
