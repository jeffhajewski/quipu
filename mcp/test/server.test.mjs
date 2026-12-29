import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildCoreStdioArgs,
  createCoreTransport,
  createMcpServer,
  detectGitProjectId,
  normalizeGitOrigin,
  resolveCliMcpOptions,
} from "../src/server.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "../..");
const coreDir = path.join(root, "core");
const coreBinary = path.join(coreDir, "zig-out", "bin", "quipu");

test("initialize advertises tools capability", async () => {
  const server = createMcpServer(async () => {
    throw new Error("transport should not be called");
  });

  const response = await server.handleMessage({
    jsonrpc: "2.0",
    id: "init",
    method: "initialize",
    params: {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "test", version: "0.0.0" },
    },
  });

  assert.equal(response.jsonrpc, "2.0");
  assert.equal(response.id, "init");
  assert.equal(response.result.serverInfo.name, "quipu-mcp");
  assert.deepEqual(response.result.capabilities.tools, {});
  assert.deepEqual(response.result.capabilities.resources, {});
  assert.deepEqual(response.result.capabilities.prompts, {});
  assert.match(response.result.instructions, /quipu:\/\/core\/project/);
  assert.match(response.result.instructions, /quipu_retrieve/);
  assert.match(response.result.instructions, /options\.thinkingMode/);
  assert.match(response.result.instructions, /"continuation"/);
  assert.match(response.result.instructions, /"expansive"/);
  assert.match(response.result.instructions, /quipu_remember/);
  assert.match(response.result.instructions, /toolCalls/);
  assert.match(response.result.instructions, /observations/);
  assert.match(response.result.instructions, /quipu_feedback/);
});

test("tools/list exposes Quipu protocol tools", async () => {
  const server = createMcpServer(async () => {
    throw new Error("transport should not be called");
  });

  const response = await server.handleMessage({
    jsonrpc: "2.0",
    id: "tools",
    method: "tools/list",
    params: {},
  });
  const names = response.result.tools.map((tool) => tool.name);

  assert.ok(names.includes("quipu_health"));
  assert.ok(names.includes("quipu_verify"));
  assert.ok(names.includes("quipu_remember"));
  assert.ok(names.includes("quipu_retrieve"));
  assert.ok(names.includes("quipu_answer"));
  assert.ok(names.includes("quipu_inspect"));
  assert.ok(names.includes("quipu_forget"));
  assert.ok(names.includes("quipu_core_get"));
  assert.ok(names.includes("quipu_core_update"));
  assert.ok(names.includes("quipu_core_consolidate"));
  assert.ok(names.includes("quipu_sleep"));
  assert.ok(names.includes("quipu_metathink_run"));
  assert.ok(names.includes("quipu_world_sync"));
  assert.ok(names.includes("quipu_aggregate"));
  assert.ok(names.includes("quipu_cartridge_export"));
  assert.ok(names.includes("quipu_cartridge_list"));
  assert.ok(names.includes("quipu_preflight"));
  assert.ok(names.includes("quipu_zoom"));
  assert.ok(names.includes("quipu_branch_create"));
  assert.ok(names.includes("quipu_branch_list"));
  assert.ok(names.includes("quipu_branch_diff"));
  assert.ok(names.includes("quipu_branch_merge"));
  assert.ok(names.includes("quipu_branch_abort"));

  const byName = new Map(response.result.tools.map((tool) => [tool.name, tool]));
  assert.equal((byName.get("quipu_core_get").inputSchema.required ?? []).includes("scope"), false);
  assert.equal((byName.get("quipu_core_update").inputSchema.required ?? []).includes("scope"), false);
  assert.equal((byName.get("quipu_core_consolidate").inputSchema.required ?? []).includes("scope"), false);
  assert.deepEqual(byName.get("quipu_retrieve").inputSchema.$defs.retrieveOptions.properties.thinkingMode, {
    type: "string",
    enum: ["auto", "convergent", "continuation", "expansive", "aggregative"],
  });
  assert.deepEqual(byName.get("quipu_answer").inputSchema.$defs.answerOptions.properties.thinkingMode, {
    type: "string",
    enum: ["auto", "convergent", "continuation", "expansive", "aggregative"],
  });
});

test("tools/call forwards options.thinkingMode on quipu_retrieve and quipu_answer", async () => {
  const calls = [];
  const server = createMcpServer(async (request) => {
    calls.push(request);
    return {
      jsonrpc: "2.0",
      id: request.id,
      result: {
        retrievalId: "q_ret_cog",
        method: request.method,
        thinkingMode: request.params.options?.thinkingMode ?? null,
      },
    };
  });

  const retrieveResp = await server.handleMessage({
    jsonrpc: "2.0",
    id: "ret-cog",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: {
        query: "Where did we leave off on the lock contention hypothesis?",
        scope: { projectId: "repo:test" },
        options: { thinkingMode: "continuation" },
      },
    },
  });
  const answerResp = await server.handleMessage({
    jsonrpc: "2.0",
    id: "ans-cog",
    method: "tools/call",
    params: {
      name: "quipu_answer",
      arguments: {
        query: "What cross-project mechanisms handle backpressure?",
        scope: { projectId: "repo:test" },
        options: { thinkingMode: "expansive" },
      },
    },
  });

  assert.equal(calls.length, 2);
  assert.equal(calls[0].method, "memory.retrieve");
  assert.equal(calls[0].params.options.thinkingMode, "continuation");
  assert.equal(retrieveResp.result.structuredContent.thinkingMode, "continuation");
  assert.equal(calls[1].method, "memory.answer");
  assert.equal(calls[1].params.options.thinkingMode, "expansive");
  assert.equal(answerResp.result.structuredContent.thinkingMode, "expansive");
});

test("tools/call delegates sleep, preflight, zoom, and branch tools with defaultScope merging", async () => {
  const calls = [];
  const server = createMcpServer(
    async (request) => {
      calls.push(request);
      return {
        jsonrpc: "2.0",
        id: request.id,
        result: { ok: true, method: request.method, params: request.params },
      };
    },
    { defaultScope: { projectId: "repo:crucible" } },
  );

  await server.handleMessage({
    jsonrpc: "2.0",
    id: "s1",
    method: "tools/call",
    params: { name: "quipu_sleep", arguments: { waves: 2, mode: "auto" } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "p1",
    method: "tools/call",
    params: { name: "quipu_preflight", arguments: { intent: "step onto hollow diamond", stateTags: ["warm_vent"] } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "z1",
    method: "tools/call",
    params: { name: "quipu_zoom", arguments: { qid: "q_play_123", depth: 2 } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "b1",
    method: "tools/call",
    params: { name: "quipu_branch_create", arguments: { name: "probe-lever-b" } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "b2",
    method: "tools/call",
    params: {
      name: "quipu_branch_abort",
      arguments: { branchId: "br_1", distillFailure: true, hypothesis: "Lever B opens vault" },
    },
  });

  assert.equal(calls.length, 5);
  assert.equal(calls[0].method, "memory.sleep.run");
  assert.deepEqual(calls[0].params.scope, { projectId: "repo:crucible" });
  assert.equal(calls[1].method, "memory.preflight");
  assert.deepEqual(calls[1].params.scope, { projectId: "repo:crucible" });
  assert.equal(calls[2].method, "memory.zoom");
  assert.equal(calls[2].params.qid, "q_play_123");
  assert.equal(calls[3].method, "memory.branch.create");
  assert.equal(calls[4].method, "memory.branch.abort");
  assert.deepEqual(calls[4].params.scope, { projectId: "repo:crucible" });
});

test("tools/call delegates quipu_answer to memory.answer", async () => {
  const calls = [];
  const server = createMcpServer(async (request) => {
    calls.push(request);
    return {
      jsonrpc: "2.0",
      id: request.id,
      result: {
        retrievalId: "q_ret_1",
        answer: "Use pnpm.",
        provider: "deterministic",
        model: null,
        context: {
          core: [],
          currentFacts: [],
          preferences: [],
          procedural: [],
          patterns: [],
          threads: [],
          episodes: [],
          warnings: [],
        },
        items: [],
        tokenEstimate: 12,
        confidence: 0.9,
        warnings: [],
      },
    };
  });

  const response = await server.handleMessage({
    jsonrpc: "2.0",
    id: "ans",
    method: "tools/call",
    params: {
      name: "quipu_answer",
      arguments: {
        query: "What package manager?",
        scope: { projectId: "repo:test" },
        options: { readerReasoning: true },
      },
    },
  });

  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, "memory.answer");
  assert.equal(calls[0].params.options.readerReasoning, true);
  assert.equal(response.result.structuredContent.answer, "Use pnpm.");
});

test("createCoreTransport surfaces missing binary spawn errors without unhandled crash", async () => {
  const transport = createCoreTransport({ binary: "/nonexistent/quipu-missing", timeoutMs: 2000 });
  try {
    await new Promise((r) => setTimeout(r, 50));
    await assert.rejects(
      () => transport.send({ jsonrpc: "2.0", id: "1", method: "system.health", params: {} }),
      /Failed to spawn Quipu binary|ENOENT/,
    );
  } finally {
    transport.close();
  }
});

test("resources/list and resources/read expose project docs", async () => {
  const server = createMcpServer(async () => {
    throw new Error("transport should not be called");
  });

  const listed = await server.handleMessage({
    jsonrpc: "2.0",
    id: "resources",
    method: "resources/list",
    params: {},
  });
  const uris = listed.result.resources.map((resource) => resource.uri);

  assert.ok(uris.includes("quipu://docs/readme"));
  assert.ok(uris.includes("quipu://protocol/methods-schema"));

  const read = await server.handleMessage({
    jsonrpc: "2.0",
    id: "read",
    method: "resources/read",
    params: { uri: "quipu://docs/readme" },
  });

  assert.equal(read.result.contents[0].uri, "quipu://docs/readme");
  assert.equal(read.result.contents[0].mimeType, "text/markdown");
  assert.match(read.result.contents[0].text, /# Quipu/);
});

test("prompts/list and prompts/get expose Quipu workflows", async () => {
  const server = createMcpServer(async () => {
    throw new Error("transport should not be called");
  });

  const listed = await server.handleMessage({
    jsonrpc: "2.0",
    id: "prompts",
    method: "prompts/list",
    params: {},
  });
  const names = listed.result.prompts.map((prompt) => prompt.name);

  assert.ok(names.includes("quipu_retrieve_context"));
  assert.ok(names.includes("quipu_remember_turn"));

  const prompt = await server.handleMessage({
    jsonrpc: "2.0",
    id: "prompt",
    method: "prompts/get",
    params: {
      name: "quipu_retrieve_context",
      arguments: { query: "What test command should I run?", projectId: "repo:test" },
    },
  });

  assert.match(prompt.result.messages[0].content.text, /quipu_retrieve/);
  assert.match(prompt.result.messages[0].content.text, /repo:test/);
});

test("tools/call delegates retrieve arguments to Quipu JSON-RPC", async () => {
  const calls = [];
  const server = createMcpServer(async (request) => {
    calls.push(request);
    return {
      jsonrpc: "2.0",
      id: request.id,
      result: {
        ok: true,
        method: request.method,
        params: request.params,
      },
    };
  });

  const response = await server.handleMessage({
    jsonrpc: "2.0",
    id: "call",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: {
        query: "What package manager should I use?",
        scope: { projectId: "repo:test" },
        needs: ["current_facts"],
      },
    },
  });

  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, "memory.retrieve");
  assert.deepEqual(calls[0].params.scope, { projectId: "repo:test" });
  assert.equal(response.result.structuredContent.method, "memory.retrieve");
  assert.equal(JSON.parse(response.result.content[0].text).params.query, "What package manager should I use?");
});

test("tools/call reports Quipu RPC errors as tool errors", async () => {
  const server = createMcpServer(async (request) => ({
    jsonrpc: "2.0",
    id: request.id,
    error: {
      code: "invalid_request",
      message: "bad retrieve request",
      details: { field: "query" },
    },
  }));

  const response = await server.handleMessage({
    jsonrpc: "2.0",
    id: "bad",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: { scope: { projectId: "repo:test" } },
    },
  });

  assert.equal(response.result.isError, true);
  assert.equal(response.result.structuredContent.code, "invalid_request");
  assert.equal(response.result.structuredContent.details.field, "query");
});

test("unknown tool returns a JSON-RPC invalid params error", async () => {
  const server = createMcpServer(async () => {
    throw new Error("transport should not be called");
  });

  const response = await server.handleMessage({
    jsonrpc: "2.0",
    id: "missing",
    method: "tools/call",
    params: {
      name: "quipu_missing",
      arguments: {},
    },
  });

  assert.equal(response.error.code, -32602);
  assert.match(response.error.message, /unknown Quipu tool/);
});

test("quipu_core_consolidate tool and defaultScope merging preserve explicit caller scope", async () => {
  const calls = [];
  const server = createMcpServer(
    async (request) => {
      calls.push(request);
      return {
        jsonrpc: "2.0",
        id: request.id,
        result: {
          blockQid: "q_core_1",
          blockKey: request.params.blockKey ?? "project_summary",
          status: "stored",
          sourceCount: 4,
        },
      };
    },
    {
      defaultScope: {
        projectId: "repo:default-workspace",
        userId: "alice",
      },
    },
  );

  const init = await server.handleMessage({
    jsonrpc: "2.0",
    id: "init-scoped",
    method: "initialize",
    params: {},
  });
  assert.match(init.result.instructions, /projectId=repo:default-workspace/);

  const consolidated = await server.handleMessage({
    jsonrpc: "2.0",
    id: "cons-1",
    method: "tools/call",
    params: {
      name: "quipu_core_consolidate",
      arguments: { limit: 15 },
    },
  });
  assert.equal(consolidated.result.structuredContent.blockQid, "q_core_1");
  assert.equal(calls[0].method, "memory.core.consolidate");
  assert.deepEqual(calls[0].params, {
    limit: 15,
    scope: { projectId: "repo:default-workspace", userId: "alice" },
  });

  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ret-override",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: {
        query: "deployment checklist",
        scope: { projectId: "repo:explicit-override" },
      },
    },
  });
  assert.equal(calls[1].method, "memory.retrieve");
  assert.deepEqual(calls[1].params.scope, {
    projectId: "repo:explicit-override",
    userId: "alice",
  });

  await server.handleMessage({
    jsonrpc: "2.0",
    id: "core-unscoped",
    method: "tools/call",
    params: {
      name: "quipu_core_get",
      arguments: {
        scope: { projectId: null },
      },
    },
  });
  assert.equal(calls[2].method, "memory.core.get");
  assert.deepEqual(calls[2].params.scope, {
    projectId: null,
    userId: "alice",
  });

  const unscopedCalls = [];
  const unscopedServer = createMcpServer(async (request) => {
    unscopedCalls.push(request);
    return { jsonrpc: "2.0", id: request.id, result: { blocks: [] } };
  });
  await unscopedServer.handleMessage({
    jsonrpc: "2.0",
    id: "core-empty-default",
    method: "tools/call",
    params: {
      name: "quipu_core_get",
      arguments: { blockKey: "project_summary" },
    },
  });
  assert.deepEqual(unscopedCalls[0].params, {
    blockKey: "project_summary",
    scope: {},
  });
});

test("git auto-scope detection and CLI/env scope resolution", async () => {
  assert.equal(normalizeGitOrigin("https://github.com/acme/quipu.git"), "repo:acme/quipu");
  assert.equal(normalizeGitOrigin("git@github.com:acme/quipu.git"), "repo:acme/quipu");
  assert.equal(normalizeGitOrigin("ssh://git@github.com/acme/quipu.git"), "repo:acme/quipu");
  assert.equal(normalizeGitOrigin("/Users/dev/projects/local-repo.git"), "repo:local-repo");

  const nonGitDir = mkdtempSync(path.join(tmpdir(), "quipu-nongit-"));
  const localGitBase = mkdtempSync(path.join(tmpdir(), "quipu-git-"));
  const localRepoDir = path.join(localGitBase, "sample-service");
  spawnSync("git", ["init", localRepoDir], { stdio: "ignore" });

  try {
    assert.equal(detectGitProjectId(nonGitDir), null);
    assert.equal(detectGitProjectId(localRepoDir), "repo:sample-service");

    spawnSync("git", ["remote", "add", "origin", "git@github.com:acme/sample-service.git"], {
      cwd: localRepoDir,
      stdio: "ignore",
    });
    assert.equal(detectGitProjectId(localRepoDir), "repo:acme/sample-service");

    const cliDetected = resolveCliMcpOptions({
      argv: [],
      env: { QUIPU_USER_ID: "dev-user" },
      cwd: localRepoDir,
    });
    assert.equal(cliDetected.autoScope, true);
    assert.deepEqual(cliDetected.defaultScope, {
      projectId: "repo:acme/sample-service",
      userId: "dev-user",
    });

    const envDisabled = resolveCliMcpOptions({
      argv: [],
      env: { QUIPU_MCP_AUTO_SCOPE: "off", QUIPU_USER_ID: "dev-user" },
      cwd: localRepoDir,
    });
    assert.equal(envDisabled.autoScope, false);
    assert.deepEqual(envDisabled.defaultScope, { userId: "dev-user" });

    const flagDisabled = resolveCliMcpOptions({
      argv: ["--auto-scope", "off"],
      env: {},
      cwd: localRepoDir,
    });
    assert.equal(flagDisabled.autoScope, false);
    assert.deepEqual(flagDisabled.defaultScope, {});

    const envOverride = resolveCliMcpOptions({
      argv: [],
      env: { QUIPU_PROJECT_ID: "repo:custom-override" },
      cwd: localRepoDir,
    });
    assert.deepEqual(envOverride.defaultScope, { projectId: "repo:custom-override" });

    const calls = [];
    const autoServer = createMcpServer(
      async (request) => {
        calls.push(request);
        return { jsonrpc: "2.0", id: request.id, result: { results: [] } };
      },
      { autoScope: true, cwd: localRepoDir },
    );
    await autoServer.handleMessage({
      jsonrpc: "2.0",
      id: "search-auto",
      method: "tools/call",
      params: {
        name: "quipu_search",
        arguments: { query: "migrations" },
      },
    });
    assert.deepEqual(calls[0].params.scope, { projectId: "repo:acme/sample-service" });
  } finally {
    rmSync(nonGitDir, { recursive: true, force: true });
    rmSync(localGitBase, { recursive: true, force: true });
  }
});

test("live dynamic resources and quipu://core/{blockKey} templates delegate to Quipu", async () => {
  const calls = [];
  const server = createMcpServer(
    async (request) => {
      calls.push(request);
      if (request.method === "system.health") {
        return {
          jsonrpc: "2.0",
          id: request.id,
          result: { status: "ok", version: "0.1.0" },
        };
      }
      return {
        jsonrpc: "2.0",
        id: request.id,
        result: {
          blocks: [
            {
              qid: "q_core_1",
              blockKey: request.params.blockKey,
              scope: request.params.scope,
              text: `Block ${request.params.blockKey}`,
              managedBy: "system",
            },
          ],
        },
      };
    },
    {
      defaultScope: {
        tenantId: "acme",
        userId: "alice",
        projectId: "repo:quipu",
      },
    },
  );

  const listed = await server.handleMessage({
    jsonrpc: "2.0",
    id: "res-list",
    method: "resources/list",
    params: {},
  });
  const uris = listed.result.resources.map((r) => r.uri);
  assert.ok(uris.includes("quipu://health"));
  assert.ok(uris.includes("quipu://core/project"));
  assert.ok(uris.includes("quipu://core/user"));

  const templates = await server.handleMessage({
    jsonrpc: "2.0",
    id: "tpl-list",
    method: "resources/templates/list",
    params: {},
  });
  assert.deepEqual(
    templates.result.resourceTemplates.map((t) => t.uriTemplate),
    ["quipu://core/{blockKey}"],
  );

  const healthRead = await server.handleMessage({
    jsonrpc: "2.0",
    id: "read-health",
    method: "resources/read",
    params: { uri: "quipu://health" },
  });
  assert.equal(healthRead.result.contents[0].mimeType, "application/json");
  assert.equal(JSON.parse(healthRead.result.contents[0].text).status, "ok");
  assert.equal(calls[0].method, "system.health");

  const projectRead = await server.handleMessage({
    jsonrpc: "2.0",
    id: "read-project",
    method: "resources/read",
    params: { uri: "quipu://core/project" },
  });
  assert.equal(JSON.parse(projectRead.result.contents[0].text).blocks[0].blockKey, "project_summary");
  assert.deepEqual(calls[1].params, {
    scope: { tenantId: "acme", userId: "alice", projectId: "repo:quipu" },
    blockKey: "project_summary",
  });

  const userRead = await server.handleMessage({
    jsonrpc: "2.0",
    id: "read-user",
    method: "resources/read",
    params: { uri: "quipu://core/user" },
  });
  assert.equal(JSON.parse(userRead.result.contents[0].text).blocks[0].blockKey, "user_preferences");
  assert.deepEqual(calls[2].params, {
    scope: { tenantId: "acme", userId: "alice" },
    blockKey: "user_preferences",
  });

  const customRead = await server.handleMessage({
    jsonrpc: "2.0",
    id: "read-custom",
    method: "resources/read",
    params: { uri: "quipu://core/architecture%2Fdecisions" },
  });
  assert.equal(JSON.parse(customRead.result.contents[0].text).blocks[0].blockKey, "architecture/decisions");
  assert.deepEqual(calls[3].params, {
    scope: { tenantId: "acme", userId: "alice", projectId: "repo:quipu" },
    blockKey: "architecture/decisions",
  });
});

test("tools/call defaults logRetrieval=true when sessionId is passed and supports quipu_verify", async () => {
  const calls = [];
  const server = createMcpServer(async (request) => {
    calls.push(request);
    return {
      jsonrpc: "2.0",
      id: request.id,
      result: { ok: true, method: request.method, params: request.params },
    };
  });

  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ret-synapse",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: {
        query: "barcode scanner journal sync limit",
        sessionId: "mcp-sess-1",
        thinkingMode: "auto",
        time: { validAt: "2026-04-08T00:00:00Z", eventStart: "2026-04-01T00:00:00Z", eventEnd: "2026-04-08T00:00:00Z" },
      },
    },
  });

  // Explicit logRetrieval: false is still respected when caller overrides it.
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ret-no-log",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: {
        query: "quiet probe",
        sessionId: "mcp-sess-1",
        options: { logRetrieval: false },
      },
    },
  });

  const verifyResp = await server.handleMessage({
    jsonrpc: "2.0",
    id: "ver-1",
    method: "tools/call",
    params: {
      name: "quipu_verify",
      arguments: { leaks: true },
    },
  });

  assert.equal(calls.length, 3);
  assert.equal(calls[0].method, "memory.retrieve");
  assert.equal(calls[0].params.sessionId, "mcp-sess-1");
  assert.equal(calls[0].params.options.logRetrieval, true);
  assert.equal(calls[0].params.options.thinkingMode, "auto");
  assert.deepEqual(calls[0].params.time, {
    validAt: "2026-04-08T00:00:00Z",
    eventWindowStart: "2026-04-01T00:00:00Z",
    eventWindowEnd: "2026-04-08T00:00:00Z",
  });
  assert.equal(calls[1].params.options.logRetrieval, false);
  assert.equal(calls[2].method, "system.verify");
  assert.deepEqual(calls[2].params, { leaks: true });
  assert.equal(verifyResp.result.structuredContent.method, "system.verify");
});

test("LatticeDB 0.24.0 env and CLI passthrough for local GGUF embeddings, reranker, and encryption key", () => {
  const fromEnv = resolveCliMcpOptions({
    argv: ["--no-auto-scope"],
    env: {
      QUIPU_DB_PATH: "/tmp/encrypted.lattice",
      QUIPU_EMBEDDING_PROVIDER: "local",
      QUIPU_RERANKER_URL: "local",
      QUIPU_ENCRYPTION_KEY: "vault-passphrase",
    },
  });
  assert.equal(fromEnv.embeddingProvider, "local");
  assert.equal(fromEnv.rerankerUrl, "local");
  assert.equal(fromEnv.encryptionKey, "vault-passphrase");
  assert.deepEqual(fromEnv.coreArgs, [
    "--db",
    "/tmp/encrypted.lattice",
    "--encryption-key",
    "vault-passphrase",
    "--embedding-provider",
    "local",
    "--reranker-url",
    "local",
    "serve-stdio",
  ]);
  assert.equal(fromEnv.coreEnv.QUIPU_EMBEDDING_PROVIDER, "local");
  assert.equal(fromEnv.coreEnv.QUIPU_RERANKER_URL, "local");
  assert.equal(fromEnv.coreEnv.QUIPU_ENCRYPTION_KEY, "vault-passphrase");

  const fromCli = resolveCliMcpOptions({
    argv: [
      "--no-auto-scope",
      "--db",
      "/tmp/cli.lattice",
      "--embedding-provider",
      "local",
      "--reranker-url",
      "local://bge-reranker",
      "--encryption-key",
      "cli-secret",
    ],
    env: {},
  });
  assert.deepEqual(
    buildCoreStdioArgs(fromCli),
    [
      "--db",
      "/tmp/cli.lattice",
      "--encryption-key",
      "cli-secret",
      "--embedding-provider",
      "local",
      "--reranker-url",
      "local://bge-reranker",
      "serve-stdio",
    ],
  );
});

test("MCP delegates metathink, world_sync, aggregate, cartridge tools, new retrieve options, and --mount/--workspace-root passthrough", async () => {
  const calls = [];
  const server = createMcpServer(
    async (request) => {
      calls.push(request);
      return {
        jsonrpc: "2.0",
        id: request.id,
        result: { ok: true, method: request.method, params: request.params },
      };
    },
    { defaultScope: { projectId: "repo:parity" } },
  );

  await server.handleMessage({
    jsonrpc: "2.0",
    id: "mt1",
    method: "tools/call",
    params: { name: "quipu_metathink_run", arguments: { mode: "auto", limit: 10 } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ws1",
    method: "tools/call",
    params: { name: "quipu_world_sync", arguments: { workspaceRoot: "/workspace/repo", dryRun: true } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ag1",
    method: "tools/call",
    params: { name: "quipu_aggregate", arguments: { slotKey: "project.dep" } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ce1",
    method: "tools/call",
    params: { name: "quipu_cartridge_export", arguments: { outputPath: "/tmp/pack.lattice" } },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "cl1",
    method: "tools/call",
    params: { name: "quipu_cartridge_list", arguments: {} },
  });
  await server.handleMessage({
    jsonrpc: "2.0",
    id: "ret_agg",
    method: "tools/call",
    params: {
      name: "quipu_retrieve",
      arguments: {
        query: "All services",
        thinkingMode: "aggregative",
        options: { cacheLayout: "two_tier", salienceThreshold: 0.3, twoHop: true },
      },
    },
  });

  assert.deepEqual(
    calls.map((c) => c.method),
    [
      "memory.metathink.run",
      "memory.world.sync",
      "memory.aggregate",
      "memory.cartridge.export",
      "memory.cartridge.list",
      "memory.retrieve",
    ],
  );
  assert.deepEqual(calls[0].params.scope, { projectId: "repo:parity" });
  assert.deepEqual(calls[1].params.scope, { projectId: "repo:parity" });
  assert.deepEqual(calls[2].params.scope, { projectId: "repo:parity" });
  assert.deepEqual(calls[3].params.scope, { projectId: "repo:parity" });
  assert.equal(calls[5].params.options.thinkingMode, "aggregative");
  assert.equal(calls[5].params.options.cacheLayout, "two_tier");
  assert.equal(calls[5].params.options.salienceThreshold, 0.3);
  assert.equal(calls[5].params.options.twoHop, true);

  const cliOpts = resolveCliMcpOptions({
    argv: [
      "--no-auto-scope",
      "--db",
      "/tmp/main.lattice",
      "--mount",
      "/tmp/cart1.lattice",
      "--mount",
      "/tmp/cart2.lattice",
      "--workspace-root",
      "/workspace/repo",
    ],
    env: {},
  });
  assert.deepEqual(cliOpts.coreArgs, [
    "--db",
    "/tmp/main.lattice",
    "--mount",
    "/tmp/cart1.lattice",
    "--mount",
    "/tmp/cart2.lattice",
    "--workspace-root",
    "/workspace/repo",
    "serve-stdio",
  ]);
});

const hasZig = spawnSync("zig", ["version"], { stdio: "ignore" }).status === 0;

test("tools/call can reach the Quipu core stdio process", { skip: !hasZig }, async () => {
  if (!(process.env.QUIPU_SKIP_ZIG_BUILD === "1" && existsSync(coreBinary))) {
    const build = spawnSync("zig", ["build"], {
      cwd: coreDir,
      env: { ...process.env, ZIG_GLOBAL_CACHE_DIR: "/tmp/quipu-zig-cache" },
      stdio: "inherit",
    });
    assert.equal(build.status, 0);
  }

  const tempDir = mkdtempSync(path.join(tmpdir(), "quipu-mcp-"));
  const dbPath = path.join(tempDir, "mcp.lattice");
  const transport = createCoreTransport({
    binary: coreBinary,
    args: ["--db", dbPath, "--llm-provider", "none", "serve-stdio"],
  });
  const server = createMcpServer((request) => transport.send(request), {
    defaultScope: { projectId: "repo:mcp-e2e" },
  });
  try {
    const response = await server.handleMessage({
      jsonrpc: "2.0",
      id: "health",
      method: "tools/call",
      params: {
        name: "quipu_health",
        arguments: {},
      },
    });

    assert.equal(response.result.structuredContent.status, "ok");
    assert.equal(response.result.structuredContent.protocolVersion, "2026-04-quipu-v1");

    const remembered = await server.handleMessage({
      jsonrpc: "2.0",
      id: "rem",
      method: "tools/call",
      params: {
        name: "quipu_remember",
        arguments: {
          messages: [{ role: "user", content: "This repo uses pnpm and just test." }],
        },
      },
    });
    assert.equal(remembered.result.structuredContent.status, "stored");

    const consolidated = await server.handleMessage({
      jsonrpc: "2.0",
      id: "cons",
      method: "tools/call",
      params: {
        name: "quipu_core_consolidate",
        arguments: {},
      },
    });
    assert.equal(consolidated.result.structuredContent.blockKey, "project_summary");
    assert.equal(consolidated.result.structuredContent.status, "stored");
    assert.ok(consolidated.result.structuredContent.sourceCount >= 1);

    const projectCore = await server.handleMessage({
      jsonrpc: "2.0",
      id: "res-proj",
      method: "resources/read",
      params: { uri: "quipu://core/project" },
    });
    const parsedCore = JSON.parse(projectCore.result.contents[0].text);
    assert.equal(parsedCore.blocks.length, 1);
    assert.match(parsedCore.blocks[0].text, /Consolidated memory:/);
  } finally {
    transport.close();
    rmSync(tempDir, { recursive: true, force: true });
  }
});
