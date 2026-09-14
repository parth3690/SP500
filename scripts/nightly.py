"""Run reproducible regressions without touching the running app or its ledgers."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / ".nightly-reports"


def isolated_environment(work: Path) -> dict:
    # No inherited provider keys and no dotenv loading in either test server.
    allowed = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC",
               "DISPLAY", "XAUTHORITY", "PLAYWRIGHT_BROWSERS_PATH", "ALPHA_BROWSER_CHANNEL")
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update(PYTHON_DOTENV_DISABLED="1", PRELOAD_DASHBOARD="false",
               EVIDENCE_DB_PATH=str(work / "unit.sqlite3"), ALPHA_NIGHTLY_WORK=str(work),
               NEXT_TELEMETRY_DISABLED="1", CI="1", TZ="America/Chicago")
    return env


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop_process(process: subprocess.Popen) -> None:
    # Only signal our own process group, never servers discovered by port number.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


@contextmanager
def prevent_sleep():
    guard = None
    try:
        if sys.platform == "darwin":
            # Scope the assertion to this run; never wake the display or change power settings.
            guard = subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        yield
    finally:
        if guard is not None:
            stop_process(guard)


def run_stage(name: str, command: list, cwd: Path, env: dict, report: Path,
              timeout: float = 180) -> dict:
    started = time.monotonic()
    result = {"name": name, "status": "failed", "log": f"{name}.log"}
    process = None
    with (report / result["log"]).open("w") as output:
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            result["exitCode"] = process.wait(timeout=timeout)
            result["status"] = "passed" if process.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            result["error"] = f"Timed out after {timeout} seconds"
        except OSError as error:
            result["error"] = str(error)
        finally:
            if process is not None:
                stop_process(process)
    result["seconds"] = round(time.monotonic() - started, 2)
    print(f"{name}: {result['status']} ({result['seconds']}s)", flush=True)
    return result


def wait_ready(url: str, process: subprocess.Popen, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    last_error = "not ready"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Test server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, ValueError) as error:
            last_error = str(error)
        time.sleep(.25)
    raise RuntimeError(f"Test server readiness timeout: {last_error}")


def save_report(report: Path, stages: list, started: str) -> dict:
    passed = bool(stages) and all(stage["status"] == "passed" for stage in stages)
    summary = {"status": "passed" if passed else "failed", "startedAt": started,
               "finishedAt": datetime.now(timezone.utc).isoformat(),
               "reportDirectory": str(report), "stages": stages,
               "dataMode": "synthetic, isolated; no live-feed accuracy claim"}
    markdown = [f"# Nightly Regression: {summary['status'].upper()}", "", f"Started: {started}", "",
                "Synthetic data; temporary databases and servers. Production ledgers are not used.", "",
                "| Stage | Result | Seconds | Log |", "| --- | --- | --- | --- |"]
    for stage in stages:
        log = stage.get("log", "")
        markdown.append(f"| {stage['name']} | {stage['status']} | {stage.get('seconds', '')} | {log} |")
        if stage.get("error"):
            markdown.append(f"\n{stage['name']}: {stage['error']}\n")
    markdown.extend(["", "See browser.json/browser.xml for individual cases and browser-artifacts/ for failed traces.",
                     "A green run is regression evidence, not proof of market-data correctness or trading profitability."])
    for destination in (report / "summary.json", REPORTS / "latest.json"):
        destination.write_text(json.dumps(summary, indent=2) + "\n")
    for destination in (report / "summary.md", REPORTS / "latest.md"):
        destination.write_text("\n".join(markdown) + "\n")
    return summary


def execute(report: Path, stages: list) -> None:
    frontend = ROOT / "frontend"
    node = shutil.which("node")
    if not node or not (frontend / "node_modules/@playwright/test/cli.js").exists():
        stages.append({"name": "prerequisites", "status": "failed",
                       "error": "Node and frontend dependencies required. Run npm ci in frontend."})
        return
    with tempfile.TemporaryDirectory(prefix="alpha-nightly-") as temporary:
        scratch = Path(temporary)
        work = scratch / "data"
        work.mkdir()
        (work / ".alpha-nightly").touch()
        env = isolated_environment(work)
        stages.append(run_stage("runner-tests", [sys.executable, "-m", "unittest", "discover", "-s",
                                "tests/nightly", "-p", "test_*.py", "-v"], ROOT, env, report))
        stages.append(run_stage("backend-tests", [sys.executable, "-m", "unittest", "discover", "-s",
                                "tests", "-v"], ROOT / "backend", env, report))
        stages.append(run_stage("diff-check", ["git", "diff", "--check"], ROOT, env, report))
        isolated_frontend = scratch / "frontend"
        shutil.copytree(frontend, isolated_frontend, ignore=shutil.ignore_patterns(
            "node_modules", ".next*", ".env*", "*.tsbuildinfo", "out", "dist", "test-results", "playwright-report"))
        (isolated_frontend / "node_modules").symlink_to(frontend / "node_modules", target_is_directory=True)
        api_port, web_port = free_port(), free_port()
        while web_port == api_port:
            web_port = free_port()
        env.update(ALPHA_TEST_URL=f"http://127.0.0.1:{web_port}",
                   ALPHA_TEST_API=f"http://127.0.0.1:{api_port}",
                   ALPHA_NIGHTLY_REPORT=str(report), NEXT_DIST_DIR=".next")
        env["NEXT_PUBLIC_API_BASE_URL"] = env["ALPHA_TEST_API"]
        env["ALLOWED_ORIGINS"] = env["ALPHA_TEST_URL"]
        if "ALPHA_BROWSER_CHANNEL" not in env and Path("/Applications/Google Chrome.app").exists():
            env["ALPHA_BROWSER_CHANNEL"] = "chrome"
        build = run_stage("frontend-build", [node, str(frontend / "node_modules/next/dist/bin/next"), "build"],
                          isolated_frontend, env, report, timeout=300)
        stages.append(build)
        if build["status"] != "passed":
            stages.append({"name": "browser-tests", "status": "blocked", "error": "Production build failed"})
            return
        servers, logs = [], []
        try:
            commands = [
                ("api", [sys.executable, str(ROOT / "tests/nightly/api_fixture.py"), str(api_port)], ROOT,
                 env["ALPHA_TEST_API"] + "/health"),
                ("web", [node, str(frontend / "node_modules/next/dist/bin/next"), "start", "-H", "127.0.0.1",
                         "-p", str(web_port)], isolated_frontend, env["ALPHA_TEST_URL"])]
            for name, command, cwd, url in commands:
                log = (report / f"{name}-server.log").open("w")
                logs.append(log)
                process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                servers.append(process)
                wait_ready(url, process)
            stages.append(run_stage("browser-tests", [node, str(frontend / "node_modules/@playwright/test/cli.js"),
                                    "test", "--config", str(isolated_frontend / "playwright.config.ts")],
                                    isolated_frontend, env, report, timeout=600))
        except (OSError, RuntimeError) as error:
            stages.append({"name": "browser-tests", "status": "failed", "error": str(error),
                           "log": "api-server.log / web-server.log"})
        finally:
            for process in reversed(servers):
                stop_process(process)
            for log in logs:
                log.close()


def main() -> int:
    REPORTS.mkdir(exist_ok=True)
    with (REPORTS / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another nightly run is active; refusing to overlap.", flush=True)
            return 2
        started = datetime.now(timezone.utc)
        report = REPORTS / (started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6])
        report.mkdir()
        stages = []
        print(f"Reports: {report}", flush=True)
        try:
            with prevent_sleep():
                execute(report, stages)
        except (KeyboardInterrupt, Exception) as error:
            stages.append({"name": "runner", "status": "failed", "error": f"{type(error).__name__}: {error}"})
        summary = save_report(report, stages, started.isoformat())
        print(f"Nightly result: {summary['status'].upper()}", flush=True)
        return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    def interrupted(*_):
        raise KeyboardInterrupt("Runner received SIGTERM")

    signal.signal(signal.SIGTERM, interrupted)
    sys.exit(main())
