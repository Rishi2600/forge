"""Drive a scenario on a running Forge Cluster and screenshot the console.

  python scripts/screenshot_cluster.py --url http://127.0.0.1:9000 --out shots/cluster \\
      --scenario "load:spike,wait:12,shot:spike,deploy:v3-broken:force,wait:6,shot:canary,wait:20,shot:after"

Steps: load:<pattern>  deploy:<version>[:force]  kill  wait:<seconds>  shot:<name>
"""

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9000")
    ap.add_argument("--out", default="shots/cluster")
    ap.add_argument("--width", type=int, default=1720)
    ap.add_argument("--height", type=int, default=1020)
    ap.add_argument("--scenario", default="load:spike,wait:15,shot:spike,load:off")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path="/usr/bin/google-chrome",
                                          args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = await browser.new_page(viewport={"width": args.width, "height": args.height})
        logs = []
        page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
        await page.goto(args.url)
        await page.wait_for_timeout(2500)
        for step in args.scenario.split(","):
            kind, _, rest = step.partition(":")
            if kind == "load":
                await page.request.post(args.url + "/cluster/load", data={"pattern": rest})
            elif kind == "deploy":
                version, _, force = rest.partition(":")
                r = await page.request.post(args.url + "/cluster/rollout", data={"version": version, "force": force == "force"})
                print("deploy", version, r.status, (await r.text())[:200])
            elif kind == "kill":
                await page.request.post(args.url + "/cluster/kill", data={})
            elif kind == "wait":
                await page.wait_for_timeout(int(float(rest) * 1000))
            elif kind == "shot":
                await page.screenshot(path=str(out / f"{rest}.png"))
                print("shot", rest)
        (out / "browser_console.log").write_text("\n".join(logs))
        print("\n".join(l for l in logs if "GPU stall" not in l and "Clock" not in l)[-2000:])
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
