"""Capture the real, unmodified local application using Chrome's browser protocol.

No DOM/CSS/content changes are made. Inputs are selected with native pointer and
keyboard events. Source screenshots stay in outputs/logs; only report crops are
packaged. Chrome/Edge and the already locked websockets dependency are sufficient.
"""

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Browser:
    def __init__(self, socket_url):
        self.socket = connect(socket_url, max_size=32 * 1024 * 1024, proxy=None)
        self.serial = 0

    def command(self, method, **params):
        self.serial += 1
        self.socket.send(json.dumps(dict(id=self.serial, method=method, params=params)))
        while True:
            message = json.loads(self.socket.recv(timeout=45))
            if message.get("id") == self.serial:
                if "error" in message:
                    raise RuntimeError(str(message["error"]))
                return message.get("result", {})

    def evaluate(self, expression):
        result = self.command("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(str(result["exceptionDetails"]))
        return result["result"].get("value")

    def wait(self, expression, timeout=40):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.evaluate(expression)
            if result:
                return result
            time.sleep(0.2)
        raise TimeoutError(f"Application did not reach expected state: {expression[:180]}")

    def click(self, expression):
        rect = self.evaluate(
            f"(()=>{{const e={expression}; if(!e) return null; e.scrollIntoView({{block:'center'}}); const r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()"
        )
        if rect is None:
            raise ValueError(f"Missing UI element: {expression}")
        for kind in ["mousePressed", "mouseReleased"]:
            self.command("Input.dispatchMouseEvent", type=kind, button="left", clickCount=1, **rect)

    def select(self, label, option_text, search_text=None):
        label_js = json.dumps(label)
        container = f"[...document.querySelectorAll('[data-testid=stSelectbox]')].find(e=>e.innerText.startsWith({label_js}))"
        value = self.evaluate(f"({container}).querySelector('[role=combobox]').value")
        if option_text in value:
            return
        if search_text:
            self.click(f"({container}).querySelector('[role=combobox]')")
            self.command(
                "Input.dispatchKeyEvent",
                type="keyDown",
                key="a",
                code="KeyA",
                modifiers=2,
                windowsVirtualKeyCode=65,
            )
            self.command(
                "Input.dispatchKeyEvent",
                type="keyUp",
                key="a",
                code="KeyA",
                modifiers=2,
                windowsVirtualKeyCode=65,
            )
            self.command("Input.insertText", text=search_text)
        else:
            self.click(f"({container}).querySelector('button')")
        option = f"[...document.querySelectorAll('[role=option]')].find(e=>e.innerText.includes({json.dumps(option_text)}))"
        self.wait(f"Boolean({option})")
        self.click(option)
        self.wait("!document.querySelector('[data-testid=stStatusWidget]')")
        time.sleep(0.6)

    def screenshot(self, path, clip=None):
        params = dict(format="png", captureBeyondViewport=True)
        if clip is not None:
            params["clip"] = dict(clip, scale=1)
        else:
            bounds = self.command("Page.getLayoutMetrics")["cssContentSize"]
            params["clip"] = dict(x=0, y=0, width=bounds["width"], height=bounds["height"], scale=1)
        encoded = self.command("Page.captureScreenshot", **params)["data"]
        path.write_bytes(base64.b64decode(encoded))


def browser_executable():
    candidates = [
        os.environ.get("REPORT_BROWSER"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Chrome/Edge was not found. Set REPORT_BROWSER to its executable.")


@contextmanager
def live_application(root):
    logs = root / "outputs/logs/report_figures"
    logs.mkdir(parents=True, exist_ok=True)
    app_port, browser_port = free_port(), free_port()
    session = requests.Session()
    session.trust_env = False
    processes, handles, browser = [], [], None
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        for name, command in [
            (
                "streamlit",
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "app.py",
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    f"--server.port={app_port}",
                    "--browser.gatherUsageStats=false",
                ],
            ),
            (
                "browser",
                [
                    browser_executable(),
                    "--headless=new",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-component-update",
                    "--disable-gpu",
                    f"--remote-debugging-port={browser_port}",
                    "--remote-debugging-address=127.0.0.1",
                    f"--user-data-dir={tempfile.mkdtemp(prefix='browser-', dir=logs)}",
                    "about:blank",
                ],
            ),
        ]:
            handle = (logs / f"{name}.log").open("w", encoding="utf-8")
            handles.append(handle)
            environment = os.environ.copy()
            environment["FOOTBALL_OUTPUT_ROOT"] = str(root / "outputs")
            processes.append(
                subprocess.Popen(
                    command,
                    cwd=root,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
            )
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            try:
                health = session.get(f"http://127.0.0.1:{app_port}/_stcore/health", timeout=1)
                pages = session.get(f"http://127.0.0.1:{browser_port}/json/list", timeout=1).json()
                if health.text.strip() == "ok" and pages:
                    break
            except (requests.RequestException, ValueError):
                pass
            time.sleep(0.2)
        else:
            raise TimeoutError("Local app/browser startup failed; see outputs/logs/report_figures")
        browser = Browser(next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page"))
        browser.command(
            "Emulation.setDeviceMetricsOverride",
            width=1100,
            height=1000,
            deviceScaleFactor=2,
            mobile=False,
        )
        browser.command("Page.navigate", url=f"http://127.0.0.1:{app_port}")
        browser.wait("document.body?.innerText.includes('Positional compatibility ranking')")
        yield browser, logs, app_port
    finally:
        if browser:
            try:
                browser.command("Browser.close")
            except Exception:
                pass
            browser.socket.close()
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        for handle in handles:
            handle.close()
        session.close()


def capture(root, out, case):
    """Return an explicit capture result; absent browser support never fabricates a view."""
    try:
        with live_application(root) as (browser, logs, port):
            browser.select("Select player", case["canonical_player_id"], case["display_name"])
            browser.select("Select match observation", "match " + case["match_id"])
            browser.wait(
                f"document.body.innerText.includes({json.dumps(str(case['minutes_played'])[:4])})"
            )
            time.sleep(0.5)
            browser.screenshot(logs / "application_full.png")
            (logs / "application_dom.json").write_text(
                json.dumps(
                    browser.evaluate(
                        "[...document.querySelectorAll('[data-testid=stSelectbox], [data-testid=stPlotlyChart], [data-testid=stMetric], [data-testid=stCaptionContainer], [data-testid=stDataFrame]')].map(e=>{const r=e.getBoundingClientRect(); return {type:e.dataset.testid,text:e.innerText,rect:{x:r.x,y:r.y+window.scrollY,width:r.width,height:r.height}}})"
                    ),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            clips = compose_capture(browser, logs, out)
            return dict(
                status="captured",
                observation_id=case["observation_id"],
                model="random_forest",
                probability_method="sigmoid",
                source="actual unmodified local Streamlit app",
                capture_method="Chrome DevTools Protocol; native UI events; screenshot crops only",
                source_screenshots="outputs/logs/report_figures/application_*.png",
                application_http_health=True,
                owned_processes_stopped=True,
                crops=clips,
            )
    except (
        OSError,
        RuntimeError,
        ValueError,
        TimeoutError,
        requests.RequestException,
        WebSocketException,
    ) as error:
        return dict(
            status="blocked", reason=str(error), manual_instructions=manual_instructions(case)
        )


def manual_instructions(case):
    return (
        "Run .venv\\Scripts\\python.exe -m streamlit run app.py and open http://localhost:8501. "
        f"Keep held-out players enabled; select {case['display_name']} ({case['canonical_player_id']}), "
        f"match {case['match_id']} ({case['team']} vs {case['opponent']}, {str(case['match_date'])[:10]}), "
        "and Random Forest. Collapse the sidebar. Capture the player/match/model selectors, "
        "then the compatibility ranking and its sigmoid-probability explanation. Combine real "
        "crops on a white 1830 x 825 canvas, labelled (a)/(b), save at 300 DPI as fig07_application.png. "
        "Preserve the original captures and add their paths to the manifest; do not redraw UI or numbers."
    )


def compose_capture(browser, logs, out):
    import math

    import matplotlib.pyplot as plt
    from PIL import Image

    from positional_adaptability.core import sha256
    from positional_adaptability.visualization.report_figures import footer, save_figure

    selectors = {
        "selection": "[...document.querySelectorAll('[data-testid=stSelectbox]')].filter(e=>['Select player','Select match observation'].some(t=>e.innerText.startsWith(t)))",
        "model": "[...document.querySelectorAll('[data-testid=stSelectbox]')].filter(e=>e.innerText.startsWith('Prediction model'))",
        "role": "[...document.querySelectorAll('[data-testid=stMetric]')].filter(e=>e.innerText.startsWith('Recorded match position'))",
        "ranking": "(()=>{const caption=[...document.querySelectorAll('[data-testid=stCaptionContainer]')].find(e=>e.innerText.startsWith('Random Forest') && e.innerText.includes('sigmoid')); const table=[...document.querySelectorAll('[data-testid=stDataFrame]')][0]; return [table, caption]})()",
    }
    crops = {}
    for name, expression in selectors.items():
        viewport_width = {"role": 1500, "selection": 1200}.get(name, 1100)
        browser.command(
            "Emulation.setDeviceMetricsOverride",
            width=viewport_width,
            height=1000,
            deviceScaleFactor=2,
            mobile=False,
        )
        time.sleep(0.6)
        browser.evaluate(f"({expression})[0].scrollIntoView({{block:'center'}})")
        time.sleep(0.4)
        rect = browser.evaluate(
            f"(()=>{{const rs=({expression}).map(e=>e.getBoundingClientRect());const x=Math.min(...rs.map(r=>r.x)),y=Math.min(...rs.map(r=>r.y));return {{x,y,width:Math.max(...rs.map(r=>r.right))-x,height:Math.max(...rs.map(r=>r.bottom))-y}}}})()"
        )
        clip = {
            "x": math.floor(rect["x"]),
            "y": math.floor(rect["y"]),
            "width": math.ceil(rect["width"]) + (10 if name == "role" else 20),
            "height": math.ceil(rect["height"]) + 1,
        }
        path = logs / f"application_{name}.png"
        browser.screenshot(path, clip)
        crops[name] = {
            "source_path": path.relative_to(logs.parent.parent.parent).as_posix(),
            "sha256": sha256(path),
            "viewport_clip_css_pixels": clip,
            "viewport_width": viewport_width,
        }
    fig = plt.figure(figsize=(6.1, 2.75), facecolor="white")
    fig.text(
        0.025,
        0.965,
        "(a) Player, match and model selection",
        fontsize=8.5,
        fontweight="bold",
        va="top",
    )
    fig.text(0.665, 0.965, "(b) Ranked alternatives", fontsize=8.5, fontweight="bold", va="top")
    for name, bounds in {
        "selection": [0.025, 0.39, 0.605, 0.50],
        "model": [0.025, 0.09, 0.32, 0.26],
        "role": [0.38, 0.09, 0.25, 0.26],
        "ranking": [0.665, 0.09, 0.31, 0.80],
    }.items():
        ax = fig.add_axes(bounds)
        with Image.open(logs / f"application_{name}.png") as source:
            ax.imshow(source, interpolation="lanczos")
        ax.axis("off")
    footer(
        fig,
        "StatsBomb · Existing local app; same held-out case as the player analysis. Actual UI crops.",
    )
    save_figure(fig, out, "fig07_application", {})
    return crops
