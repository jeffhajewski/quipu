"""Interactive HTTP server for the Quipu Crucible Live Visual Web Arena (default 127.0.0.1:7339)."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse
import webbrowser

from ..provider_clients import supported_llm_provider_ids
from .agents import BASELINE_LABELS, CRUCIBLE_BASELINES, resolve_quipu_binary
from .runner import LiveRaceSession, run_crucible_benchmark
from .worlds import CRUCIBLE_WORLD_IDS, WORLD_SHIFTING_LABYRINTH, list_world_catalog


ARENA_UI_PATH = Path(__file__).resolve().parent / "arena_ui.html"
DEFAULT_ARENA_HOST = "127.0.0.1"
DEFAULT_ARENA_PORT = 7339
DEFAULT_STUDIO_URL = "http://127.0.0.1:7338"


class CrucibleArenaState:
    """Thread-safe state manager for live dual-contender races and Quipu Studio inspection."""

    def __init__(
        self,
        *,
        quipu_binary: Path | None = None,
        db_dir: Path | None = None,
        studio_url: str = DEFAULT_STUDIO_URL,
    ) -> None:
        self.quipu_binary = quipu_binary
        self.db_dir = db_dir
        self.studio_url = studio_url.rstrip("/")
        self._lock = threading.Lock()
        self._races: dict[str, LiveRaceSession] = {}
        self._race_order: list[str] = []
        self._max_races = 12
        self._studio_proc: subprocess.Popen[str] | None = None
        self._studio_temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def resolved_binary_str(self) -> str | None:
        try:
            return str(resolve_quipu_binary(self.quipu_binary))
        except FileNotFoundError:
            return None

    def start_race(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        prev_id = str(payload.get("previousRaceId") or "").strip()
        world_id = str(payload.get("worldId") or WORLD_SHIFTING_LABYRINTH).strip()
        seed = int(payload.get("seed") or 42)
        left_baseline = str(payload.get("leftBaseline") or "B2_flat_hybrid_rag").strip()
        right_baseline = str(payload.get("rightBaseline") or "B4_quipu_sleep_cognitive").strip()
        policy_name = str(payload.get("policy") or "rational").strip()
        llm_provider = str(payload.get("llmProvider") or "").strip() or None
        llm_model = str(payload.get("llmModel") or "").strip() or None
        llm_base_url = str(payload.get("llmBaseUrl") or "").strip() or None
        budget_raw = payload.get("budgetTokens")
        budget_tokens = int(budget_raw) if isinstance(budget_raw, (int, float)) and int(budget_raw) > 0 else None

        raw_db_path = str(payload.get("latticeDbPath") or "").strip()
        lattice_db_path: Path | None = None
        if raw_db_path:
            lattice_db_path = Path(raw_db_path).expanduser()
        elif self.db_dir is not None:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            lattice_db_path = self.db_dir / f"arena_{world_id}_s{seed}.lattice"

        session = LiveRaceSession(
            world_id=world_id,
            seed=seed,
            left_baseline=left_baseline,
            right_baseline=right_baseline,
            policy_name=policy_name,
            budget_tokens=budget_tokens,
            quipu_binary=self.quipu_binary,
            lattice_db_path=lattice_db_path,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )

        with self._lock:
            if prev_id and prev_id in self._races:
                old = self._races.pop(prev_id)
                if prev_id in self._race_order:
                    self._race_order.remove(prev_id)
                old.close()
            self._races[session.race_id] = session
            self._race_order.append(session.race_id)
            while len(self._race_order) > self._max_races:
                evict_id = self._race_order.pop(0)
                evicted = self._races.pop(evict_id, None)
                if evicted is not None:
                    evicted.close()

        return session.snapshot()

    def get_race(self, race_id: str) -> LiveRaceSession:
        with self._lock:
            session = self._races.get(race_id)
        if session is None:
            raise KeyError(f"Unknown or expired raceId '{race_id}'")
        return session

    def step_race(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        race_id = str(payload.get("raceId") or "").strip()
        session = self.get_race(race_id)
        manual_left = str(payload.get("manualActionLeft") or "").strip() or None
        manual_right = str(payload.get("manualActionRight") or "").strip() or None
        target_slot = str(payload.get("targetSlot") or "").strip() or None
        steps = max(1, min(4, int(payload.get("steps") or 1)))
        snap: dict[str, Any] = {}
        for idx in range(steps):
            snap = session.step(
                manual_action_left=manual_left if idx == 0 else None,
                manual_action_right=manual_right if idx == 0 else None,
                target_slot=target_slot,
            )
            if snap["left"]["awaitingNextEpisode"] and snap["right"]["awaitingNextEpisode"]:
                break
        return snap

    def next_episode(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        race_id = str(payload.get("raceId") or "").strip()
        session = self.get_race(race_id)
        return session.next_episode()

    def jump_level(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        race_id = str(payload.get("raceId") or "").strip()
        target_level = int(payload.get("targetLevel") or 1)
        session = self.get_race(race_id)
        return session.jump_to_level(target_level)

    def perturb_race(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        race_id = str(payload.get("raceId") or "").strip()
        kind = str(payload.get("kind") or "regime_shift").strip()
        session = self.get_race(race_id)
        return session.perturb(kind=kind)

    def run_matrix_benchmark(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        raw_worlds = payload.get("worlds")
        worlds = [str(w) for w in raw_worlds] if isinstance(raw_worlds, list) and raw_worlds else list(CRUCIBLE_WORLD_IDS)
        raw_seeds = payload.get("seeds")
        seeds = [int(s) for s in raw_seeds] if isinstance(raw_seeds, list) and raw_seeds else [int(payload.get("seed") or 42)]
        raw_baselines = payload.get("baselines")
        baselines = [str(b) for b in raw_baselines] if isinstance(raw_baselines, list) and raw_baselines else list(CRUCIBLE_BASELINES)
        policy_name = str(payload.get("policy") or "rational").strip()
        llm_provider = str(payload.get("llmProvider") or "").strip() or None
        llm_model = str(payload.get("llmModel") or "").strip() or None
        llm_base_url = str(payload.get("llmBaseUrl") or "").strip() or None

        return run_crucible_benchmark(
            worlds=worlds,
            seeds=seeds,
            baselines=baselines,
            policy_name=policy_name,
            quipu_binary=self.quipu_binary,
            db_dir=self.db_dir,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )

    def launch_or_check_studio(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        parsed = urlparse(self.studio_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 7338

        def _port_open() -> bool:
            try:
                with socket.create_connection((host, port), timeout=0.35):
                    return True
            except OSError:
                return False

        race_id = str(payload.get("raceId") or "").strip()
        slot = str(payload.get("slot") or "right").strip()
        db_source: Path | None = None
        if raw_db := str(payload.get("dbPath") or "").strip():
            db_source = Path(raw_db).expanduser()
        elif race_id:
            try:
                sess = self.get_race(race_id)
                st = sess.right if slot == "right" else sess.left
                if st.adapter.db_path is not None:
                    db_source = st.adapter.db_path
            except KeyError:
                pass

        if _port_open():
            return {
                "running": True,
                "studioUrl": self.studio_url,
                "dbPath": str(db_source) if db_source else None,
                "launchedNow": False,
            }

        bin_path = resolve_quipu_binary(self.quipu_binary)
        if db_source is None or not db_source.exists():
            return {
                "running": False,
                "studioUrl": self.studio_url,
                "dbPath": str(db_source) if db_source else None,
                "launchedNow": False,
                "cliCommand": f"{bin_path} studio --host {host} --port {port}",
            }

        with self._lock:
            if self._studio_proc is not None and self._studio_proc.poll() is None:
                self._studio_proc.terminate()
                try:
                    self._studio_proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._studio_proc.kill()
            if self._studio_temp_dir is None:
                self._studio_temp_dir = tempfile.TemporaryDirectory(prefix="quipu-studio-snapshot-")
            snap_db = Path(self._studio_temp_dir.name) / f"studio_{int(time.time())}.lattice"
            shutil.copy2(db_source, snap_db)
            self._studio_proc = subprocess.Popen(
                [
                    str(bin_path),
                    "--db",
                    str(snap_db),
                    "studio",
                    "--host",
                    host,
                    "--port",
                    str(port),
                    "--read-only",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )

        for _ in range(15):
            if _port_open():
                break
            time.sleep(0.1)

        return {
            "running": _port_open(),
            "studioUrl": self.studio_url,
            "dbPath": str(db_source),
            "launchedNow": True,
            "cliCommand": f"{bin_path} --db {db_source} studio --host {host} --port {port}",
        }

    def close_all(self) -> None:
        with self._lock:
            for sess in self._races.values():
                sess.close()
            self._races.clear()
            self._race_order.clear()
            if self._studio_proc is not None and self._studio_proc.poll() is None:
                self._studio_proc.terminate()
            if self._studio_temp_dir is not None:
                self._studio_temp_dir.cleanup()
                self._studio_temp_dir = None


def create_arena_http_server(
    host: str = DEFAULT_ARENA_HOST,
    port: int = DEFAULT_ARENA_PORT,
    *,
    state: CrucibleArenaState | None = None,
    bind_and_activate: bool = True,
) -> ThreadingHTTPServer:
    arena_state = state or CrucibleArenaState()

    class CrucibleRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep HTTP server quiet during tests & rapid 60fps race stepping
            return

        def _send_json(self, status: int, data: Mapping[str, Any]) -> None:
            body = json.dumps(data, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, Mapping):
                raise ValueError("JSON body must be an object")
            return dict(parsed)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                if not ARENA_UI_PATH.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "arena_ui.html missing"})
                    return
                self._send_html(ARENA_UI_PATH.read_bytes())
                return
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "quipu-crucible-arena",
                        "quipuBinary": arena_state.resolved_binary_str(),
                        "studioUrl": arena_state.studio_url,
                        "defaultDbDir": str(arena_state.db_dir) if arena_state.db_dir else None,
                    },
                )
                return
            if path == "/api/worlds":
                baselines_list = [
                    {"id": b, "label": BASELINE_LABELS[b]} for b in CRUCIBLE_BASELINES
                ] + [{"id": "HUMAN", "label": "Human Operator (Manual Control)"}]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "worlds": list_world_catalog(),
                        "baselines": baselines_list,
                        "policies": [
                            {"id": "rational", "label": "Memory-Isolated Rational"},
                            {"id": "llm", "label": "Live LLM Policy"},
                        ],
                        "llmProviders": supported_llm_provider_ids(),
                        "studioUrl": arena_state.studio_url,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint '{path}'"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                payload = self._read_json_body()
                if path == "/api/race/start":
                    self._send_json(HTTPStatus.OK, arena_state.start_race(payload))
                    return
                if path == "/api/race/step":
                    self._send_json(HTTPStatus.OK, arena_state.step_race(payload))
                    return
                if path == "/api/race/next_episode":
                    self._send_json(HTTPStatus.OK, arena_state.next_episode(payload))
                    return
                if path == "/api/race/jump_level":
                    self._send_json(HTTPStatus.OK, arena_state.jump_level(payload))
                    return
                if path == "/api/race/perturb":
                    self._send_json(HTTPStatus.OK, arena_state.perturb_race(payload))
                    return
                if path == "/api/benchmark":
                    self._send_json(HTTPStatus.OK, arena_state.run_matrix_benchmark(payload))
                    return
                if path == "/api/studio/launch":
                    self._send_json(HTTPStatus.OK, arena_state.launch_or_check_studio(payload))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint '{path}'"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover - defensive API error serialization
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    httpd = ThreadingHTTPServer((host, port), CrucibleRequestHandler, bind_and_activate=bind_and_activate)
    httpd.arena_state = arena_state  # type: ignore[attr-defined]
    return httpd


def build_server_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m quipu_evals.crucible.server",
        description="Launch the Quipu Crucible Live Interactive Visual Web Arena.",
    )
    parser.add_argument("--host", type=str, default=DEFAULT_ARENA_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_ARENA_PORT, help="Bind port (default: 7339)")
    parser.add_argument("--quipu-binary", type=Path, default=None, help="Explicit path to `quipu` binary")
    parser.add_argument("--db-dir", type=Path, default=None, help="Directory to store persistent `.lattice` brains")
    parser.add_argument("--studio-url", type=str, default=DEFAULT_STUDIO_URL, help="Quipu Studio base URL (default: http://127.0.0.1:7338)")
    parser.add_argument("--open", action="store_true", help="Open Web Arena URL in default browser on startup")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_server_arg_parser()
    args = parser.parse_args(argv)

    state = CrucibleArenaState(
        quipu_binary=args.quipu_binary,
        db_dir=args.db_dir,
        studio_url=args.studio_url,
    )
    server = create_arena_http_server(args.host, args.port, state=state)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Quipu Crucible Web Arena listening on {url} (Studio link: {args.studio_url})", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Quipu Crucible Web Arena...", flush=True)
    finally:
        server.server_close()
        state.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
