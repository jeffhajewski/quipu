"""Regenerate protocol/conformance/memory.retrieve.threads.json from the daemon test's real response.

Run it after a change that moves qids or the rendered context of that test, then update the qids the two
SDK protocol tests quote. Needs a LatticeDB 0.21.0 build: set LATTICE_INCLUDE and LATTICE_LIB_DIR, or
keep one under artifacts/lattice/latticedb-0.21.0."""
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
LATTICE = ROOT / "artifacts/lattice/latticedb-0.21.0/zig-out"
runtime = ROOT / "core/src/runtime.zig"
source = runtime.read_text()
anchor = """    const response = try threadRetrieve(&runtime, "How is my sourdough starter Bubbles doing?", 2000);
    defer allocator.free(response);
"""
assert source.count(anchor) == 1
runtime.write_text(source.replace(anchor, anchor + """    std.debug.print("FIXTURE {s}\\n", .{response});\n"""))
try:
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR="/tmp/quipu-zig-cache")
    env.setdefault("LATTICE_INCLUDE", str(LATTICE / "include"))
    env.setdefault("LATTICE_LIB_DIR", str(LATTICE / "lib"))
    out = subprocess.run(["zig", "build", "test", "--summary", "all"], cwd=ROOT / "core", env=env, capture_output=True)
finally:
    runtime.write_text(source)
line = next(l for l in out.stderr.decode(errors="replace").splitlines() if "FIXTURE " in l)
response = json.loads(line[line.index("FIXTURE ") + 8:])
response["id"] = "req_retrieve_threads"
fixture = {
    "name": "memory.retrieve with summary nodes: the threads section and session summaries",
    "request": {"jsonrpc": "2.0", "id": "req_retrieve_threads", "method": "memory.retrieve", "params": {
        "query": "How is my sourdough starter Bubbles doing?", "mode": "fts", "budgetTokens": 2000,
        "scope": {"userId": "baker"}, "time": {"validAt": "2023-05-30T12:00:00Z"},
        "options": {"includeDebug": True, "logRetrieval": False}}},
    "response": response,
}
path = ROOT / "protocol/conformance/memory.retrieve.threads.json"
path.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
result = response["result"]
print(result["prompt"])
print(json.dumps(result["trace"]["threads"]), [i["qid"] for i in result["items"]])
