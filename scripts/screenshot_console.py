"""Open the console in headless Chrome, fire demo traffic, and save screenshots.

  python scripts/screenshot_console.py --url http://127.0.0.1:8000 --out shots/
"""

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="shots")
    ap.add_argument("--width", type=int, default=1680)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--traffic", type=int, default=32)
    ap.add_argument("--delays", default="1.5,4,9")
    ap.add_argument("--slowmo", type=float, default=0, help="engine step delay (ms) while shooting")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
        )
        page = await browser.new_page(viewport={"width": args.width, "height": args.height})
        logs = []
        page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
        await page.request.post(args.url + "/api/config", data={"step_delay_ms": args.slowmo})
        await page.goto(args.url)
        await page.wait_for_timeout(2500)
        await page.screenshot(path=str(out / "00_idle.png"))
        await page.evaluate(f"fetch('/api/load', {{method:'POST', headers:{{'Content-Type':'application/json'}}, body: JSON.stringify({{n:{args.traffic}, shared_prefix:true}})}})")
        t = 0.0
        for i, d in enumerate(float(x) for x in args.delays.split(",")):
            await page.wait_for_timeout(int((d - t) * 1000))
            t = d
            await page.screenshot(path=str(out / f"{i + 1:02d}_t{d:g}s.png"))
        await page.request.post(args.url + "/api/config", data={"step_delay_ms": 0})
        (out / "browser_console.log").write_text("\n".join(logs))
        print("\n".join(logs[-20:]))
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
