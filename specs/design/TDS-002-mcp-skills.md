# TDS-002 — MCP skills

- Status: implemented
- Version: 0.15 (round 15: the main agent's behavior-preserving MCP refactoring round of 2026-12-18
    (7ba18d54 to f9882999) as D-80 and D-81: the skills tools refuse a server name naming no client
    with `Unknown MCP server: <server>`, the text of TDS-003 FR-47, instead of naming the known
    servers (FR-36); FR-24 states that a listing's lifetime counts each page's `ttlMs` from that
    page's receipt, as the code does and a new test checks; the rationale of FR-23 names the seam's
    `overall_deadline` and `paged`; FR-36's URI against the unknown-server text recorded as C-12;
    citations of this round pinned at f9882999; the grounding moved to f9882999; after the round,
    the user's decisions of 2026-12-18 as D-82 and D-83: the double parse of a remote
    `instructions()` (C-10) kept as a documented limitation, which the skills guide states, and a
    URI the model gives escaped and cut in the errors of the skills tools (FR-36 amended; C-12
    unresolved), cited at 28274e28; round 14: the grounding moved to 6d88d83, which requires haiway
    0.74.0, with no change of requirement or decision; the status set to `implemented` at the final
    code commit 61d6e42 and the grounding stated against it, with no change of requirement; round
    13: the user's decisions of 2026-12-16 on parse cost and on OQ-26 applied as D-77 and D-78:
    frontmatter nested deeper than 8 nodes refused while parsing, its closing line searched within a
    window the byte cap bounds, and `read_skill` parsing `SKILL.md` once, in
    [Frontmatter values](#frontmatter-values), FR-10, FR-27 and FR-35, superseding D-75's depth; a
    server's own description holding a control character other than whitespace refused at
    construction in FR-15 and the [`MCPServer`](#mcpserver-tds-001-change) interface, whose
    `ValueError` cases also name D-73's file URIs, closing OQ-26; the double parse of a remote
    `instructions()` recorded as C-10 and the order of the size check against the brief as C-11;
    failure modes, coverage, [Unverified](#unverified) and traceability updated; citations of this
    round pinned at 7351572 as D-79; round 12: the user's decisions of 2026-12-16 after the security
    re-check applied as D-70, D-71 and D-74, with the SubtaskManager's D-72, D-73 and D-75: a
    frontmatter byte cap of 65,536 bytes in [Frontmatter values](#frontmatter-values), FR-10 and
    FR-27, the skill URI rule widened to spaces, separators and bidirectional controls in FR-15 and
    FR-52, descriptions with non-whitespace control characters refused in FR-52, invalid directory
    children skipped as FR-70 (FR-31, FR-64, FR-69 amended), a server's frontmatter nested too
    deeply failing its entering in FR-10, and FR-61 re-run when draive moves to a newer Claude Code;
    FR-40 extended to FR-70; a server's own descriptions with control characters asked as OQ-26;
    citations of this round pinned at fae116f as D-76; round 11: the user's answers of 2026-12-16 to
    OQ-21 to OQ-25 applied as D-64 to D-68, closing every open question: FR-10, FR-23, FR-27, FR-41,
    FR-52, FR-58 to FR-61, FR-64, FR-65, [Frontmatter values](#frontmatter-values) and the
    [`MCPSkillsClient`](#mcpskillsclient) interface amended; the citations of this round pinned at
    2cb0a1a as D-69; round 10: the live check of FR-61 run on Claude Code 2.1.348 and failed,
    recorded as D-58 with A-4, A-5 and FR-60 to FR-61 updated and the shipping of
    `ClaudeCodeConfig.skills` asked as OQ-21; the SubtaskManager's decisions of 2026-12-16 applied
    as D-59 to D-62 in FR-15, FR-17 and FR-59; the review's open points asked as OQ-22 to OQ-25;
    citations of this round pinned at a682ef1 as D-63; round 9: the citations of D-56 re-pinned at
    the landed MCP swap e006f4a and the haiway grounding stated at 0.73.1 as D-57; round 8: the
    user's decision of 2026-12-15 on Q-10 applied as D-56: the body of `SKILL.md` is returned with
    every line break turned into `\n`, for `Skill.of` too, in FR-49 and FR-50; round 7: plan step
    0.4 of 2026-12-14: the citations re-grounded at 4fa0d24 as D-52, the stale rows RQ-7 and RQ-9
    and the `--disable-slash-commands` rule corrected as D-53, FR-31 clarified with the dynamic case
    moved to FR-69 as D-54, and the live probe of Claude Code 2.1.346 recorded as D-55; round 6:
    every haiway citation re-grounded at haiway 0.73.0 as D-51; round 5: the decisions of 2026-12-14
    applied as D-37 to D-50 and matched to TDS-001 v0.12; round 4: review triage D-28 to D-36)
- Date: 2026-12-18
- Author: not given by the brief
- Grounded at: f9882999 (branch `refactor/mcp`, clean before this round's edits of `specs/`), the
    last commit of the refactoring round D-81 records; the citations that name f9882999 are read
    there. D-82 and D-83, recorded after the round, cite 28274e28 (the branch's HEAD then, with
    uncommitted changes of the main agent outside `specs/`), which descends from f9882999 through
    fb18bf36 and fd1d46ab; against f9882999 it changes in `src/` and `tests/` only
    `src/draive/mcp/extensions.py` (a comment in `paged`, which moves its lines after 474 down by
    one), `src/draive/mcp/skills/client.py` (the four texts of D-83, no line moved),
    `src/draive/mcp/skills/types.py` (`_root`, which moves its lines after 65 down by seven) and
    `tests/test_mcp_skills_tools.py` (a test inserted at line 387)
    (`git diff --stat f9882999 28274e28`), so a citation naming f9882999 holds at f9882999. f9882999
    descends from 7ba18d54 on `main` (release 0.127.1), a descendant of 121b5618, the squash of
    `feature/mcp-rewrite`; the round's commits change `src/draive/mcp/client.py`, `extensions.py`,
    `server.py`, `skills/client.py`, `skills/server.py`, `skills/types.py`, `tasks/client.py`,
    `tasks/server.py`, `tests/test_mcp_client_extensions.py`,
    `tests/test_mcp_server_capabilities.py`, `tests/test_mcp_server_handlers.py`,
    `tests/test_mcp_skills_client.py` and `tests/test_mcp_skills_tools.py`
    (`git diff --stat 7ba18d54 f9882999`), and 7ba18d54 changes `tests/test_mcp_skills_client.py`
    and `tests/test_mcp_skills_server.py` against 6d88d83 but no file of `src/draive/mcp/skills/`
    (`git diff --stat 6d88d83 7ba18d54`), so a citation of one of those files at an earlier commit
    holds at that commit only. Round 14 was grounded at 6d88d83 (branch `feature/mcp-rewrite`,
    clean), the final code commit of the MCP rewrite: the last commit changing `src/` or `tests/` on
    that branch, followed only by commits changing `specs/` and `CHANGELOG.md`. 6d88d83 updates
    haiway from 0.73.1 to 0.74.0 and the other dependencies: against 61d6e42, the implementation's
    final commit, it changes `pyproject.toml`, `uv.lock`, `docs/guides/Postgres.md` and one line of
    `tests/test_mcp_tasks_job.py`, which no citation names, and no line of `src/`, so every citation
    that holds at 61d6e42 also holds at 6d88d83. The haiway files this document cites
    (`attributes/state.py`, `context/disposables.py`, `helpers/configuration.py`) are the same in
    haiway 0.73.1 and 0.74.0, which `.venv` holds since 6d88d83 (`diff -rq` of the two installs).
    Citations of draive name the commit they were read at, with `git show <commit>:<path>`, and hold
    at that commit, each an ancestor of 61d6e42 on the same branch: 7351572 (a descendant of fae116f
    implementing D-77 and D-78, D-79); fae116f (a descendant of 2cb0a1a implementing D-70 to D-75,
    D-76); 2cb0a1a (the phase-4 skills code after its review, D-69); a682ef1 (D-63); e006f4a (the
    landed MCP swap, an ancestor of a682ef1; haiway 0.73.1 and uvicorn 0.56.0 as installed in
    `.venv`). They were not re-read at 61d6e42: files they cite changed since, among them
    `src/draive/skills/types.py` (fc8dd39, which normalizes a skill body only after its frontmatter
    passed the cap) and `src/draive/mcp/skills/client.py` (a222775), so their line numbers can
    differ there (`git diff --stat <commit> 61d6e42`). Citations that name no commit are read at
    4fa0d24 (main at 6dcecab with the specification commits), an ancestor of all of them on the same
    branch, and describe the system before the MCP rewrite (D-57); citations that name 6d88d83 are
    read there; commits between 6d88d83 and 4fc4d39 change only this catalog's documents and
    `CHANGELOG.md`. 7bc4353, which D-46 and D-52 name, is "Add MCP rewrite design specs" as
    committed before the branch was rebased, on main's 328ce70; it is on no branch now. Its rebased
    counterpart b2675c3 carries the same patch on main's dbd60c1, but the trees of the two differ in
    22 files of `src/`, so the citations read at 7bc4353 are not rewritten to b2675c3
- Related: [TDS-001](TDS-001-mcp-core.md) (the MCP core this specification builds on, version 0.12;
    the changes it needed are listed in [Required from TDS-001](#required-from-tds-001) and applied
    there as its D-64); [TDS-003](TDS-003-mcp-tasks.md) (MCP Tasks extension, the specification D-6
    refers to)

## Purpose

This specification defines draive's implementation of the MCP Skills extension
(`io.modelcontextprotocol/skills`) in `draive.mcp`, built on the extension points of
[TDS-001](TDS-001-mcp-core.md): an `MCPClient` consuming the skills of a remote server as draive
skills, and an `MCPServer` serving draive skills. It also defines how skills reach the model and the
migration of the current skill consumers. Its audience are the draive maintainers who implement it.

The document is `implemented`: the open questions OQ-1 to OQ-26 are resolved
([Open questions](#open-questions)), and the implementation is complete at 61d6e42; nothing of this
document waits on haiway. The live check of FR-61 failed on Claude Code 2.1.348 (D-58); the skills
of Claude Code runs ship anyway, documented as without effect, and FR-61 is re-run when draive moves
to, or is tested against, a newer Claude Code version (D-64, D-74).

## Normative language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14
([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119),
[RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all
capitals. Quotations of the MCP specification and of its extensions keep their own capitalised
keywords; they bind the protocol, not this document.

## Glossary

Terms of [TDS-001](TDS-001-mcp-core.md#glossary) (MCP, extension, `MCPClient`, `MCPClients`,
`MCPServer`, model-visible failure, tools bridge, request metadata, host context, serving state)
keep their meaning here. "Host" alone always means the skills host below, never TDS-001's host
context.

| Term                   | Definition                                                                                                                                                                                                                                                                                                 |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Skills extension       | The MCP extension `io.modelcontextprotocol/skills`, specified by SEP-2640 and the `ext-skills` repository ([R-1](#references), [R-3](#references), [R-4](#references)).                                                                                                                                    |
| Agent Skills           | The file format of a skill: a directory with `SKILL.md` (YAML frontmatter and Markdown instructions) and supporting files ([R-8](#references)).                                                                                                                                                            |
| `Skill`                | The draive type of one skill: name, description, the list of its files by relative path, meta, and a loader reading a file on request (D-9, FR-37).                                                                                                                                                        |
| `SkillResource`        | The draive type of one file of a `Skill`: relative POSIX path and meta, without content (FR-37).                                                                                                                                                                                                           |
| Skill manifest         | The MCP `Skill` object of the extension: `uri` of `SKILL.md`, `frontmatter`, `resources` (a list of skill file entries or `"dynamic"`), optional `_meta` ([R-4](#references)).                                                                                                                             |
| Skill file entry       | One element of a manifest's `resources`: `uri`, `digest`, `size` ([R-4](#references)).                                                                                                                                                                                                                     |
| Skill URI              | The URI of a skill's `SKILL.md`, which with the originating server identifies the skill ([R-2](#references)).                                                                                                                                                                                              |
| Skill file             | `SKILL.md` or a supporting file of a skill, read through the core `resources/read` ([R-2](#references)).                                                                                                                                                                                                   |
| Digest                 | `sha256:` followed by 64 lower-case hexadecimal digits, the SHA-256 of a skill file's raw bytes; `size` is the length of the same bytes ([R-4](#references), [R-5](#references)).                                                                                                                          |
| Dynamic skill          | A skill whose manifest carries `"resources": "dynamic"` instead of entries, for generated content without stable digests ([R-5](#references)).                                                                                                                                                             |
| Remote skill           | A skill of a server, consumed by an `MCPClient`.                                                                                                                                                                                                                                                           |
| Host                   | The application that presents skills to a model; in draive, the skills tools of `MCPSkillsClient` (FR-35, FR-47). Not TDS-001's host context.                                                                                                                                                              |
| Activation             | Loading a skill's `SKILL.md` body into the model context. Reading `SKILL.md` through `resources/read` does not itself activate a skill ([R-2](#references)). In the skills tools, an activation is an entry of the activation registry: the skill and, for a dynamic skill, its read count (FR-62, FR-67). |
| Progressive disclosure | Presenting a skill in three stages: name and description up front, the `SKILL.md` body on activation, supporting files on need ([R-8](#references), Progressive disclosure).                                                                                                                               |
| Loader                 | The `SkillLoading` function of a `Skill` that returns one file's content by relative path: from a directory, from memory or from an MCP server.                                                                                                                                                            |
| Held entry             | The skill entry a remote `Skill` was built from; every read of that skill is verified against it ([R-3](#references): "the host holds the entry from which it loaded the skill").                                                                                                                          |
| `MCPSkillsClient`      | The wrapper over one `MCPClient` built with `extensions=(MCPSkillsClient,)` that lists, loads and verifies remote skills and provides the skills tools (D-11, D-43).                                                                                                                                       |
| Skills tools           | `read_skill` (catalog and activation), `read_skill_resource` (supporting files and directories) and, above the skills limit, `search_skills`, loaded from `MCPSkillsClient.tools` (D-10, D-21).                                                                                                            |

## Decisions

| ID   | Question                                                                                                                                             | Decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Source                                                                       | Date       |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- | ---------- |
| D-1  | brief                                                                                                                                                | The Skills extension is built strictly on the extension points of [TDS-001](TDS-001-mcp-core.md); TDS-001 is not edited, and what it lacks is listed as [Required from TDS-001](#required-from-tds-001), with an open question where it is a design decision.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | brief                                                                        | 2026-12-07 |
| D-2  | brief                                                                                                                                                | TDS-001 decisions bind: modern `2026-07-28` protocol only (TDS-001 D-6); Streamable HTTP only, no stdio (TDS-001 D-20); OAuth postponed, pluggable authentication hook only (TDS-001 D-34); no elicitation, prompts, completions, roots, sampling or logging (TDS-001 D-7 to D-9).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | brief                                                                        | 2026-12-07 |
| D-3  | brief                                                                                                                                                | Tool failures stay visible to the model (TDS-001 D-5); the server sets `ttlMs` `0` and `cacheScope` `"private"` (TDS-001 D-15); the client caches by `ttlMs` (TDS-001 D-14); `structuredContent` maps to artifacts (TDS-001 D-18).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | brief                                                                        | 2026-12-07 |
| D-4  | brief                                                                                                                                                | The project is pre-release: no backward-compatibility guards, new features on by default, existing callers migrated.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | brief                                                                        | 2026-12-07 |
| D-5  | brief                                                                                                                                                | Project rules bind: strict typing; haiway `State` for messages and configuration, without `from __future__ import annotations` in `State` modules; `ctx` scoping and observability; typed exceptions; each layer releases its streams in an inline `try`/`finally`; public type-specific helpers are class or static methods.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | brief                                                                        | 2026-12-07 |
| D-6  | brief                                                                                                                                                | MCP Tasks are out of scope; they get their own specification on haiway durable jobs.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | brief                                                                        | 2026-12-07 |
| D-7  | brief                                                                                                                                                | The extension's status, version and wire format are verified from the official sources; if it is experimental or draft, whether to implement it is an open question, since the project leaves experimental features off while the user asked for skills over MCP.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | brief                                                                        | 2026-12-07 |
| D-8  | [OQ-1](#oq-1--adoption-of-a-beta-extension)                                                                                                          | Implement, opt-in per side: a client declares the extension only when configured to; a server serves it only when given skills. This departs from the on-by-default rule (D-4) because MCP requires a developer opt-in for every extension, at every stage ([R-1](#references); C-2).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user                                                                         | 2026-12-07 |
| D-9  | [OQ-2](#oq-2--model-of-remote-skills)                                                                                                                | One lazy `Skill`: file references are read through an async `resource(path)` backed by a loader; local skills also stop reading their files on load, and every caller migrates.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                                                         | 2026-12-07 |
| D-10 | [OQ-3](#oq-3--presentation-to-the-model)                                                                                                             | Catalog in a tool: the activation tool's description lists the skills, its arguments are server and URI, a read tool comes with it, all through a `ToolsProvider` with no instruction changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                                                         | 2026-12-07 |
| D-11 | [OQ-4](#oq-4--plug-in-points-in-the-mcp-core)                                                                                                        | Partly superseded by D-43 (the client declares the extension through the wrapper class). Server parameter, client wrapper: `MCPServer` takes `skills` and derives both the extension and the skill files from them, the only TDS-001 change; the client side wraps an entered `MCPClient` using `request()` and `description`, with no core change.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user                                                                         | 2026-12-07 |
| D-12 | [OQ-15](#oq-15--when-the-server-prepares-entries)                                                                                                    | Partly superseded by D-37 (prepared on entering the server, which has no lifespan). On entering the lifespan: entries (digests, sizes) are prepared when the server lifespan is entered, and an invalid skill fails the entering. This extends D-11's TDS-001 change to FR-131 (RQ-7).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                                                         | 2026-12-07 |
| D-13 | [OQ-9](#oq-9--bytes-of-a-text-files-digest)                                                                                                          | UTF-8 text, else blob.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user                                                                         | 2026-12-07 |
| D-14 | [OQ-13](#oq-13--skills-methods-from-clients-not-declaring-the-extension)                                                                             | Core fallback (`-32601`). The base protocol lets the supporting party "either revert to core protocol behavior or reject the request" ([R-12](#references)).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                         | 2026-12-07 |
| D-15 | [OQ-12](#oq-12--skills-without-a-skillmd-file)                                                                                                       | Synthesize.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user                                                                         | 2026-12-07 |
| D-16 | [OQ-19](#oq-19--lazy-instructions-in-agentgenerative)                                                                                                | Private step.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | user                                                                         | 2026-12-07 |
| D-17 | [OQ-6](#oq-6--size-limits)                                                                                                                           | Warn on server, load on client.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | user                                                                         | 2026-12-07 |
| D-18 | [OQ-11](#oq-11--skill-files-in-resourceslist)                                                                                                        | The user: "What is the expected behavior from the protocol? We should either allow those only if the skill is used, or (if that is not possible) list them within resources." Applied by the main agent, since the extension is silent on `resources/list`: skill files are not listed in `resources/list`, only readable through `resources/read` and directory reads, unless a normative source requires listing; the re-check found none (C-8).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user; applied by main agent                                                  | 2026-12-07 |
| D-19 | [OQ-5](#oq-5--dynamic-remote-skills)                                                                                                                 | Load, frontmatter checked.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user                                                                         | 2026-12-07 |
| D-20 | [OQ-14](#oq-14--refresh-after-a-verification-failure)                                                                                                | Refresh, no retry.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user                                                                         | 2026-12-07 |
| D-21 | [OQ-16](#oq-16--bound-of-the-catalog-description)                                                                                                    | The user: "we should load up to defined skills limit, above the limit we should provide tool search tool automatically." Applied by the main agent: `read_skill` lists skills up to `tools(skills_limit=...)` with a stated default; above it `tools(...)` adds a `search_skills` tool taking a query and returning matching skills (name, description, server, URI), the description pointing at it; matching, result bound and ordering specified.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user; applied by main agent                                                  | 2026-12-07 |
| D-22 | [OQ-17](#oq-17--computing-digests-of-large-files)                                                                                                    | On the loop (inline), a deliberate exception to "never block the event loop", since hashing happens once per lifespan entering and once per client read (C-9).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user                                                                         | 2026-12-07 |
| D-23 | [OQ-7](#oq-7--directory-reading)                                                                                                                     | Both sides.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user                                                                         | 2026-12-07 |
| D-24 | [OQ-8](#oq-8--disambiguating-skill-names)                                                                                                            | Prefix on collision.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user                                                                         | 2026-12-07 |
| D-25 | [OQ-18](#oq-18--caching-verified-files)                                                                                                              | Cache per entering; since D-39 a client is entered once, so the cache lives as long as the wrapper.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | user                                                                         | 2026-12-07 |
| D-26 | [OQ-10](#oq-10--skills-over-the-tools-bridge)                                                                                                        | Partly superseded by D-64 (the skills ship although the live check fails). Serve skills: `ClaudeCodeConfig` takes skills and the bridge serves them; Claude Code opts in on its side. Claude Code's support is beta and unverified, so a live check passes before this ships; the main agent runs the probe.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user                                                                         | 2026-12-07 |
| D-27 | RQ-8, C-7                                                                                                                                            | `MCPClient.identifier` is kept: today it is a plain instance attribute (`src/draive/mcp/client.py:285`, `297`), which TDS-001 types as a read-only property `-> str`; a table omission of TDS-001, not a new client-side change.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent                                                                   | 2026-12-07 |
| D-28 | Review finding 1                                                                                                                                     | A read outside the file list raises per variant: a local or in-memory skill raises `SkillResourceMissing`; a remote skill with a file list raises `SkillVerificationFailed` with reason `"unlisted"` from `Skill.resource` and from the skills tools, since the extension counts it as a verification failure, which triggers FR-45.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (review triage)                                                   | 2026-12-07 |
| D-29 | Review finding 4                                                                                                                                     | The loader of a remote skill verifies the full frontmatter when it loads `SKILL.md`, so one `instructions()` satisfies both FR-49 and FR-27.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage)                                                   | 2026-12-07 |
| D-30 | Review finding 5                                                                                                                                     | Frontmatter is normalized from parsed YAML to JSON values as [Frontmatter values](#frontmatter-values) defines (timestamps to ISO 8601 strings, keys to strings), the same on the server (FR-10) and the client (FR-27), then compared structurally.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (review triage)                                                   | 2026-12-07 |
| D-31 | Review finding 6                                                                                                                                     | A verification failure also drops the cached listing, so no later call reuses the stale entry through FR-24.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage)                                                   | 2026-12-07 |
| D-32 | Review finding 7                                                                                                                                     | `SkillUnavailable` loses the reason `"declined"`, unreachable after D-17 and D-19.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | main agent (review triage)                                                   | 2026-12-07 |
| D-33 | Review finding 8                                                                                                                                     | The activation registry belongs to the `ToolsProvider` returned by each `MCPSkillsClient.tools(...)` call: it lives as long as that provider instance, persists across its `load()` calls, is safe for concurrent tool calls, and is never shared between two providers.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | main agent (review triage)                                                   | 2026-12-07 |
| D-34 | Review finding 9                                                                                                                                     | Superseded by D-40. Concurrent cache misses on one file URI and digest are coalesced into a single `resources/read`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (review triage)                                                   | 2026-12-07 |
| D-35 | Review finding 10                                                                                                                                    | The client follows `nextCursor` of `resources/directory/read` with the cycle stop of TDS-001 FR-19.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (review triage)                                                   | 2026-12-07 |
| D-36 | Review finding 10                                                                                                                                    | When a client's `skills/list` fails or the client is not entered, `tools(...).load()` and `search_skills` skip it with a warning (`ctx.log_warning`, exception type, no payload) and use the other clients; a later `read_skill` for that server fails visibly to the model.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage)                                                   | 2026-12-07 |
| D-37 | U1: haiway-native hosting                                                                                                                            | `MCPServer` becomes a haiway `Disposable` whose entering prepares the skill entries and returns a private serving `State` (TDS-001 D-69, FR-131); there is no `MCPServer.lifespan`; the tools bridge is its own small host (TDS-001 FR-161). Partly supersedes D-12.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user, 2026-12-14                                                             | 2026-12-14 |
| D-38 | U4: private extension seam                                                                                                                           | The extension types are private to `draive.mcp` (TDS-001 D-72); the public surface of this extension is `MCPServer(skills=...)` and `MCPSkillsClient`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | user, 2026-12-14                                                             | 2026-12-14 |
| D-39 | U5: single-use client                                                                                                                                | `MCPClient` cannot be entered again (TDS-001 D-73, FR-172); this drops FR-53 and the re-entry clause of FR-62; each wrapper owns its extension declaration, so a wrapper over a client lacking the extension cannot be built (form: D-43).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user, 2026-12-14                                                             | 2026-12-14 |
| D-40 | U7: smaller cuts                                                                                                                                     | Drop FR-63 (coalesced reads). Supersedes D-34.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user, 2026-12-14                                                             | 2026-12-14 |
| D-41 | S1: two MCP servers in one host context                                                                                                              | At most one `MCPServer` per host context; a shadowed server's endpoint refuses every request with a fixed error, logged (TDS-001 D-76, FR-114).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14 | 2026-12-14 |
| D-42 | S2: `close_timeout`                                                                                                                                  | `MCPServer(close_timeout=...)` is removed; the bridge passes its `grace` to its uvicorn server (TDS-001 D-77, FR-117).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14 | 2026-12-14 |
| D-43 | S3: client wrapper form                                                                                                                              | `MCPSkillsClient(client)` raises `ValueError` when the client was not built with its extension; the client declares extensions by taking the wrapper classes, `MCPClient.streamable_http(..., extensions=(MCPSkillsClient,))`, and each wrapper class carries its private extension declaration (TDS-001 D-78, FR-173). Partly supersedes D-11.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | SubtaskManager (delegated by the user's decision U5 / within U1), 2026-12-14 | 2026-12-14 |
| D-44 | T1: optional wire fields                                                                                                                             | Optional wire fields are `T \| Missing = Missing`; `T \| None` only where the wire value is `null`; every decode that ignores unknown fields names `from_json(..., ignore_extra=True)` (TDS-001 D-79).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-45 | T3: dynamic-skill read counter                                                                                                                       | The read counter of a dynamic skill moves out of the immutable `Skill` into the activation that owns the read window; the migration notes say that a `Skill` with a loader is not serializable and compares loaders by identity, and that a `ClaudeCodeConfig` with skills is not storable (A-6).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-46 | M4: citations                                                                                                                                        | Every draive and library citation is re-grounded at 7bc4353 (haiway 0.72.0, uvicorn 0.56.0).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-47 | M5: TDS-001 version                                                                                                                                  | Cite TDS-001 version 0.12; the Required-from-TDS-001 table names the TDS-001 FR or D that applied each row; `Depends on` points at TDS-001 FRs, not RQ rows.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-48 | cross-spec review of 2026-12-14: "host"                                                                                                              | The two places that said "host" in TDS-001's sense (the `MCPServer` interface and the skill entries) say "host context", as the Glossary requires.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-49 | [OQ-20](#oq-20--read-limit-of-dynamic-skills-outside-the-skills-tools)                                                                               | Resource tool counts too: each tool that `Skill.resources_tool()` returns (and so the resources tool of each agent of `Agent.from_skill`) counts the bytes read through it from a dynamic skill, the per-turn `skill.instructions()` reads of FR-38 not counted, and fails reads past 16 MiB for as long as that tool exists; `Skill.resource` called directly stays uncapped. A small addition with its own requirement and test (FR-68); the cap then lasts for the tool's lifetime, not per activation, since such an agent never loads the skill again.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | user, 2026-12-14                                                             | 2026-12-14 |
| D-50 | review of 2026-12-14 (read limit wording)                                                                                                            | D-49's wording is narrowed to what FR-68 counts: the reads of the resources tool of an `Agent.from_skill` agent, not its per-turn `skill.instructions()` reads (FR-38); FR-41 has the guide state that the cap lasts for the tool's lifetime, so a long-lived `Agent.from_skill` agent's resource reads fail permanently once 16 MiB is reached; FR-28 and FR-29 cite FR-68 and D-49 next to FR-67.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (review triage), 2026-12-14                                       | 2026-12-14 |
| D-51 | haiway 0.73.0 citations (brief of 2026-12-14)                                                                                                        | Every haiway citation is re-grounded at haiway 0.73.0, diffed against 0.72.0: the `State` class moved from `attributes/state.py:996` to `1027`; `attributes/state.py:377-391`, `context/disposables.py:107-171` and `helpers/configuration.py:266-283` are unchanged. No requirement of this document changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-52 | citations after the Claude Code login change (brief of 2026-12-14, plan step 0.4)                                                                    | Every citation of the current system is re-grounded at 4fa0d24 by finding each cited block of 7bc4353 at its new lines (`src/draive/claude/launch.py`, `agent.py`, `src/draive/__init__.py`, `CHANGELOG.md`); `src/draive/codex/config.py` lost the feature `skill_search`, so its skill features are cited at `810` and `836`. No statement about the current system changed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-53 | stale text of plan step 0.4 (brief of 2026-12-14)                                                                                                    | RQ-7 and RQ-9 state what TDS-001 v0.12 applies (entering the server, no `close_timeout`), keeping the v0.9 wording as a record; the `--disable-slash-commands` rule has one wording, FR-60's, in FR-60, RQ-12, A-5 and [Unverified](#unverified): a run with skills omits the flag when the live check of FR-61 shows that it hides skills the bridge serves, and otherwise gets it as every run does, exactly when no plugin directory is configured (derived: the flag is already omitted for plugin runs, `src/draive/claude/launch.py:844-851`, and D-26 asks for nothing more).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-54 | FR-31 clause on dynamic skills (brief of 2026-12-14)                                                                                                 | The clause "for a dynamic skill, when `resources/read` of it is answered with `-32602`" is read as written and moved to FR-69: `read_skill_resource` of a URI of an activated dynamic skill sends `resources/read` first, and only its `-32602` on a server declaring `directoryRead: true` routes the URI to `resources/directory/read`, whose children are returned unfiltered; a second `-32602` reports the file missing (FR-34, FR-36), and a listing adds nothing to the read count of FR-67, which counts files. Derived from FR-31 v0.6, FR-34, FR-36 and FR-67; no decision changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-55 | live probe of 2026-12-14 (brief of 2026-12-14)                                                                                                       | Claude Code 2.1.346 never declared the skills extension and never sent `skills/list`, also to a server declaring skills and `resources` ([R-13](#references)): recorded as an early negative signal for FR-61 in A-4 and [Unverified](#unverified). D-26 is unchanged; FR-61 itself was not run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (brief), 2026-12-14                                               | 2026-12-14 |
| D-56 | Q-10 of 2026-12-15: line breaks of the `SKILL.md` body                                                                                               | "normalize to LF": the parser of `SKILL.md` turns every line break `str.splitlines` recognizes (CRLF, CR, U+2028 and the others) into `\n` and drops the break ending the last line, as the parser at 4fa0d24 did (`src/draive/skills/types.py:467`, `507` at 4fa0d24); this applies to `Skill.from_directory` and to `Skill.of`, whose instructions go through the same parser, so `Skill.of` instructions holding CR or U+2028 come back with `\n` (FR-49, FR-50).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user, 2026-12-15                                                             | 2026-12-15 |
| D-57 | citations after the MCP swap landed (brief of 2026-12-16)                                                                                            | The commit of branch `mcp-swap` that D-56's citations named is squashed into e006f4a on `feature/mcp-rewrite` and is on no branch any more: those citations (`src/draive/skills/types.py:806-853`, `tests/test_skills_lazy.py:422-466`) are re-pinned at e006f4a, where each cited block is at the same lines. Citations that name no commit stay read at 4fa0d24, the system before the rewrite. haiway citations hold at 0.73.1, whose Python sources are those of 0.73.0 (per the brief). No statement about the system changed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-58 | live check of FR-61 (brief of 2026-12-16)                                                                                                            | FR-61 was run on 2026-12-16 with draive at e365739 and Claude Code 2.1.348 ([R-14](#references)) and fails: Claude Code declared only `io.modelcontextprotocol/tasks`, sent the bridge only `server/discover` and `resources/list`, never `skills/list` or `resources/read`, with `--disable-slash-commands`, without it, and without it with `--tools Skill`; the model never used the skill. A-4 fails for 2.1.348. The flag hides nothing the bridge serves on 2.1.348, since Claude Code never reaches the bridge's skills either way, so FR-60's rule keeps it on every run with skills exactly when no plugin directory is configured, as the code does (`src/draive/claude/launch.py:871-880` at a682ef1). Whether `ClaudeCodeConfig.skills` ships while FR-61 fails is OQ-21.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-59 | a dynamic `Skill` given to `MCPServer`                                                                                                               | `MCPServer(skills=...)` raises `ValueError` at construction for a `Skill` whose `resources` is `"dynamic"` (FR-15), derived from FR-14 (a server never sends a dynamic entry) and from FR-15's precedent (a configuration the server cannot serve fails construction instead of being dropped); `src/draive/mcp/skills/server.py:53-75`, `269-278` at a682ef1.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | SubtaskManager, 2026-12-16                                                   | 2026-12-16 |
| D-60 | URIs of FR-15's collision check                                                                                                                      | FR-15's collision check covers every exact URI of the server: the URIs of its `Resource`s and of its argument-less resource templates, since both are read by exact URI before a skill file would be (TDS-001 FR-53; `src/draive/mcp/server.py:219-222`, `709-710` at a682ef1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | SubtaskManager, 2026-12-16                                                   | 2026-12-16 |
| D-61 | skill preparation in the Claude Code bridge                                                                                                          | The bridge enters its `MCPServer`, which prepares the skill entries (FR-17), in the task of the run before uvicorn starts, so the run's timeout and its cancellation interrupt the skills' loaders (FR-59; `src/draive/claude/_bridge.py:73-90` at a682ef1; tests `test_the_budget_of_the_run_interrupts_preparing_the_skills` and `test_a_cancellation_interrupts_preparing_the_skills`, `tests/test_claude_tools.py:852`, `874` at a682ef1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | SubtaskManager, 2026-12-16                                                   | 2026-12-16 |
| D-62 | preparation outside a haiway scope                                                                                                                   | The preparation of FR-17 runs in its own `ctx.scope("draive.mcp.skills")`, nested in the current scope when there is one, so a host that enters `MCPServer` outside any haiway scope (`asgi()` under a `ServerContext` lifespan) still prepares the skills, also with loaders that need a scope (`src/draive/mcp/skills/server.py:78-99` at a682ef1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | SubtaskManager, 2026-12-16                                                   | 2026-12-16 |
| D-63 | citations of round 10 (brief of 2026-12-16)                                                                                                          | The citations added in round 10 name a682ef1 and are read with `git show a682ef1:<path>`, as the worktree holds uncommitted edits of another agent; earlier citations keep their commits. No statement about the system changed beyond D-58 to D-62.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-64 | [OQ-21](#oq-21--skills-of-claude-code-runs-while-claude-code-ignores-them)                                                                           | Partly superseded by D-74 (the cadence of FR-61). "Keep, document unused" (offered as "Keep, documented as unused"): `ClaudeCodeConfig.skills` and the bridge's serving of skills ship although the live check of FR-61 failed on Claude Code 2.1.348 (D-58); the guide states that the field has no effect for now (FR-41); FR-61 changes from a gate on shipping to a check re-run on Claude Code updates. Partly supersedes D-26 (a live check passes before this ships).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | user, 2026-12-16                                                             | 2026-12-16 |
| D-65 | [OQ-22](#oq-22--yaml-aliases-in-skill-frontmatter)                                                                                                   | Partly superseded by D-70 (a byte cap). "Refuse aliases", with no size cap: frontmatter holding a YAML anchor or alias has no JSON value; on the client a frontmatter verification failure (FR-27, refreshed per FR-45), for a server's own skills a frontmatter error that fails entering the server (FR-10, FR-17; through the Claude Code bridge `ClaudeCodeUnavailable`); detected without expanding the aliases.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user, 2026-12-16; applied by main agent                                      | 2026-12-16 |
| D-66 | [OQ-23](#oq-23--overall-deadline-of-paged-skills-listings)                                                                                           | "Core's deadline": the `skills/list` listing and the `resources/directory/read` paging of `MCPSkillsClient` run under the listing deadline of TDS-001 FR-19 (all pages of one listing or directory read together within the client's `request_timeout`) and raise `MCPTimeout` when it passes; the skills tools skip that client per FR-65; the private helper of the deadline moves from `src/draive/mcp/client.py` into the private extension seam (`src/draive/mcp/extensions.py`), the core's behavior unchanged.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | user, 2026-12-16; applied by main agent                                      | 2026-12-16 |
| D-67 | [OQ-24](#oq-24--validation-of-remote-skill-names-descriptions-and-uris)                                                                              | Widened by D-71 and D-72. "Reject invalid entries" (offered as "Validate entries"): a remote entry has to pass the Agent Skills name and description rules that `Skill` and `Skill.from_directory` apply to local skills, and an entry whose `uri` or a file URI holds a control character is refused; a failing entry is skipped from listings with a warning and makes `skill(uri)` raise `SkillUnavailable` reason `"invalid"`, as FR-52 does for every invalid entry. Control characters are C0 (U+0000 to U+001F), DEL (U+007F) and C1 (U+0080 to U+009F), as the main agent applied the answer, since no source of this document defines them.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user, 2026-12-16; applied by main agent                                      | 2026-12-16 |
| D-68 | [OQ-25](#oq-25--sharing-one-skills-tools-provider)                                                                                                   | "Document per agent" (offered as "Per agent, documented"): a provider from `MCPSkillsClient.tools(...)` is meant for one agent or conversation, and sharing it shares activations and read counts; stated in one sentence by the guide (FR-41) and by the docstring of `MCPSkillsClient.tools` ([`MCPSkillsClient`](#mcpskillsclient)); no redesign.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user, 2026-12-16; applied by main agent                                      | 2026-12-16 |
| D-69 | citations of round 11 (brief of 2026-12-16)                                                                                                          | The citations added in round 11 name 2cb0a1a and are read with `git show 2cb0a1a:<path>`, as another agent implements D-64 to D-68 in the worktree without a commit yet. 87110ab moved the conversion OQ-22 cites as `frontmatter_values` (`src/draive/mcp/skills/types.py:182-200` at a682ef1) into `ParsedSkillFile.with_values` (`src/draive/skills/types.py:876-892` at 2cb0a1a), called by the client (`src/draive/mcp/skills/client.py:755` at 2cb0a1a) and the server (`src/draive/mcp/skills/server.py:313` at 2cb0a1a); OQ-22 keeps its citations at a682ef1 as the record of what was asked. No statement about the system changed beyond D-64 to D-68.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-70 | frontmatter size guard (asked 2026-12-16 after the security re-check measured frontmatter without aliases parsing at 2.2 s per MB on the event loop) | "Byte cap" (offered as recommended); amends D-65's "no size cap": a frontmatter larger than 65,536 bytes (64 KiB) fails before it is parsed wherever frontmatter becomes JSON values ([Frontmatter values](#frontmatter-values)): on the client a frontmatter verification failure (FR-27, refreshed per FR-45), for a server's own skills a frontmatter failure of the entering (FR-10, FR-17); `Skill.from_directory` and `Skill.from_file` are unchanged. The size is that of the UTF-8 text between the `---` lines as parsed, line breaks as `\n`, without the break ending its last line. 64 KiB was the question's default; nothing in the code or this document argued for another value (the checked frontmatter fields are bounded at 64, 1,024 and 500 characters for name, description and compatibility, `src/draive/skills/types.py:795-816` at fae116f). One owner: `_FRONTMATTER_LIMIT` (`src/draive/skills/types.py:928-930` at fae116f).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | user, 2026-12-16; applied by SubtaskManager                                  | 2026-12-16 |
| D-71 | three hardening gaps outside D-67 (asked 2026-12-16)                                                                                                 | "Close all three" (offered as recommended); widens D-67: (1) skill URIs refuse, besides control characters, line and paragraph separators, bidirectional controls and spaces; (2) a remote description holding control characters is an invalid entry; (3) the child URIs and `mimeType` values of directory listings are checked for control characters.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | user, 2026-12-16; applied by SubtaskManager                                  | 2026-12-16 |
| D-72 | characters of D-71                                                                                                                                   | Rule (b) extended to a server's own descriptions by D-78. As the SubtaskManager applied D-71: (a) no skill URI (an entry's `uri`, a file entry's URI, a directory child's URI) holds a C0 (U+0000 to U+001F), DEL (U+007F) or C1 (U+0080 to U+009F) character, a character of Unicode category Zs, Zl or Zp (U+0020, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F, U+205F, U+3000), or a bidirectional control U+061C, U+200E, U+200F, U+202A to U+202E or U+2066 to U+2069; one owner, `is_skill_uri` over `_NOT_IN_SKILL_URI` (`src/draive/mcp/skills/types.py:33-39`, `236-242` at fae116f); this overrides FR-52 acceptance 5 of v0.11, which accepted U+00A0. (b) The control characters of a description are the C0, DEL and C1 characters that Python's `str.isspace()` does not treat as whitespace (U+0000 to U+0008, U+000E to U+001B, U+007F to U+0084, U+0086 to U+009F); whitespace controls stay accepted, as the catalog collapses whitespace and a YAML folded description ends in a line break (`types.py:208-210`). (c) A directory child whose URI breaks (a) or whose `mimeType` holds a C0, DEL or C1 character is skipped with a warning and the other children kept (`types.py:245-258`, `src/draive/mcp/skills/client.py:555-570`).                                                                                                                                                                                                                                                                                                     | SubtaskManager, 2026-12-16, within D-71                                      | 2026-12-16 |
| D-73 | a server's own skill files under the rule of D-72 (a)                                                                                                | `MCPServer(skills=...)` raises `ValueError` at construction for a skill one of whose file paths yields a URI breaking D-72 (a) (`my file.md`), since its draive clients would refuse the whole entry (FR-15, FR-52; `src/draive/mcp/skills/server.py:85-89` at fae116f).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | SubtaskManager, 2026-12-16, derived from D-71                                | 2026-12-16 |
| D-74 | cadence of FR-61 (asked 2026-12-16: "on Claude Code updates" of D-64 read as a run for each Claude Code version released after 2.1.348)              | "When draive bumps CC": the live check of FR-61 is re-run when draive moves to, or is tested against, a newer Claude Code version, not for every released version.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | user, 2026-12-16                                                             | 2026-12-16 |
| D-75 | a server's own frontmatter nested too deeply                                                                                                         | Partly superseded by D-77 (a depth of 8 nodes, not the parser's recursion). A served skill's `SKILL.md` frontmatter nested deeper than the YAML parser recurses (Python's `RecursionError`) fails the entering with the same `ValueError` as other invalid frontmatter (FR-10, FR-17; `src/draive/mcp/skills/server.py:315-330` at fae116f), as the client already reports it as a frontmatter verification failure (`src/draive/mcp/skills/client.py:778-791` at fae116f).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | SubtaskManager, 2026-12-16                                                   | 2026-12-16 |
| D-76 | citations of round 12 (brief of 2026-12-16)                                                                                                          | The citations added in round 12 name fae116f and are read with `git show fae116f:<path>`; earlier citations keep their commits. FR-40's range is extended from FR-68 to FR-70, as its intent covers every requirement not withdrawn (derived). No statement about the system changed beyond D-70 to D-75.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-77 | parse cost (asked 2026-12-16 by the SubtaskManager after the security re-check of fae116f)                                                           | "Depth limit + one parse". (a) Frontmatter nested deeper than 8 nodes has no JSON value and is refused while it is parsed, wherever frontmatter becomes JSON values ([Frontmatter values](#frontmatter-values)): every node counts, scalars included, the root mapping is depth 1, and Agent Skills frontmatter needs 3 (a string of the `metadata` map); on the client a frontmatter verification failure (FR-27, refreshed per FR-45), for a server's own skill a `ValueError` failing the entering (FR-10, FR-17). One owner: `_FRONTMATTER_DEPTH`, enforced in `_UnaliasedLoader.compose_node` (`src/draive/skills/types.py:956-992` at 7351572). Supersedes D-75's "nested deeper than the YAML parser recurses"; `RecursionError` is no longer reachable on these paths. (b) `read_skill` reuses the parse that verified `SKILL.md`, one parse per call (FR-35; `src/draive/mcp/skills/client.py:673-705`, `1099-1126` at 7351572); a remote `Skill.instructions()` still parses twice, the loader's `with_values` and then `from_file` (`src/draive/skills/types.py:604-608` at 7351572), since removing that would change the public `SkillLoading` interface: a known residual (C-10). (c) On the path where frontmatter becomes JSON values the closing `---` line is searched within `2 * _FRONTMATTER_LIMIT + 7` characters after the opening line, without splitting the file into lines; `ParsedSkillFile.from_file` searches the whole content as before; line breaks are normalized as before (`src/draive/skills/types.py:866-906`, `911-949` at 7351572). | user, 2026-12-16; applied by SubtaskManager                                  | 2026-12-16 |
| D-78 | [OQ-26](#oq-26--control-characters-in-a-servers-own-descriptions)                                                                                    | "Refuse at construction": `MCPServer(skills=...)` raises `ValueError` for a skill whose description holds a C0, DEL or C1 character that `str.isspace()` does not treat as whitespace, the rule of D-72 (b) (FR-15). One owner, `is_skill_description` (`src/draive/mcp/skills/types.py:245-255` at 7351572), used by the server's construction check (`src/draive/mcp/skills/server.py:75-76` at 7351572) and by the client's entry check (`types.py:209` at 7351572, FR-52).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | user, 2026-12-16                                                             | 2026-12-16 |
| D-79 | citations of round 13 (brief of 2026-12-16)                                                                                                          | The citations added in round 13 name 7351572 and are read with `git show 7351572:<path>`; earlier citations keep their commits. 7351572 descends from fae116f through e3debf3 (every PyYAML failure of a frontmatter translated into `ValueError`), 7e93b3f (a frontmatter integer too long for a decimal string refused) and c28fad2 (uv pinned), which this round does not record. No statement about the system changed beyond D-77 and D-78.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | main agent (brief), 2026-12-16                                               | 2026-12-16 |
| D-80 | unknown server named by a skills tool (MCP refactoring round, brief of 2026-12-18: "MCP refactoring round, behavior-preserving")                     | `read_skill` and `read_skill_resource` given a `server` that names none of their clients raise `ToolError` `Unknown MCP server: <server>`, the text TDS-003 FR-47 fixes for the tasks tools, with `<server>` escaped and cut as the client's log lines are (line ends and other unprintable characters escaped as in a Python literal, at most 128 characters, then `...`), and send nothing; they no longer list the known servers. One router, `routed` of the private seam (TDS-001 D-137), serves both extensions (1dcae1e3; `src/draive/mcp/extensions.py:409-430`, `src/draive/mcp/skills/client.py:1049`, `1078` and `tests/test_mcp_skills_tools.py:355-372` at f9882999). Until now the text was `` Unknown skill server `<server>`, the servers are: <identifiers joined by `, `> ``, the name unescaped (`src/draive/mcp/skills/client.py:1080-1091` at 7ba18d54). The one observable change of the round. Amends FR-36.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | main agent (MCP refactoring round)                                           | 2026-12-18 |
| D-81 | citations of round 15 (MCP refactoring round, brief of 2026-12-18)                                                                                   | The citations added in round 15 name f9882999 and are read there; earlier citations keep their commits. The round changes no behavior beyond D-80: the paging of `skills/list` and `resources/directory/read` (FR-23, FR-24, FR-64), its deadline, cursor-cycle stop and per-page expiry included, is the seam's `paged`, which the core's `tools/list` shares (2b1cb265; `src/draive/mcp/extensions.py:465-495`, `src/draive/mcp/skills/client.py:341-355`, `545-551` at f9882999), bounded by `overall_deadline`, the former `listing_deadline` of D-66 (fc452302; TDS-001 D-137); the root of a skill entry, its `uri` without the final `SKILL.md`, is the property `root` of `MCPSkillManifest` and `MCPDynamicSkillManifest`, which the entry check and the client read (f9882999; `src/draive/mcp/skills/types.py:74-77`, `88-91`, `233`, `src/draive/mcp/skills/client.py:92`, `572`, `783`, `827` at f9882999); the server's results take their cache fields from `RESULT_CACHE` (0697397c; `src/draive/mcp/skills/server.py:237`, `252`, `272` at f9882999). FR-24's statement now says that each page's `ttlMs` counts from that page's receipt, which the client did before the round (`src/draive/mcp/skills/client.py:360`, `377` at 7ba18d54) and the new test `test_listing_lifetime_counts_each_page_from_its_receipt` checks (`tests/test_mcp_skills_client.py:548-566` at f9882999).                                                                                                                                                                     | main agent (MCP refactoring round)                                           | 2026-12-18 |
| D-82 | parse of a remote `SKILL.md` per read (asked 2026-12-18 by the main agent after the MCP refactoring round)                                           | "Leave as is": a remote `Skill.instructions()` keeps parsing `SKILL.md` twice on every read, cached content included, once when its loader verifies the file (`ParsedSkillFile.with_values`, `src/draive/mcp/skills/client.py:798` at 28274e28; FR-27) and once for the instructions (`ParsedSkillFile.from_file`, `src/draive/skills/types.py:604-608` at 28274e28; FR-49); changed content is verified again either way. As the question put it: about 0.4 ms per read of a normal file and about 1 to 1.5 s per read of a worst-case one at the 64 KiB frontmatter cap, which only a hostile or unusual server sends ([Unverified](#unverified)). A documented limitation: C-10 stays, and the skills guide says so in one sentence (`docs/guides/Skills.md`, Consuming Skills, uncommitted at this round, so cited by its heading). Rejected: a memo of parses keyed by the content's digest, a private hand-over of the verifying parse to `instructions()`, and a change of the public `SkillLoading` interface. No code changes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | user, 2026-12-18                                                             | 2026-12-18 |
| D-83 | model-given skill URIs in the errors of the skills tools (asked 2026-12-18 by the main agent after the MCP refactoring round)                        | "Escape them (Recommended)": `read_skill` and `read_skill_resource` put the `uri` the model gave into their `ToolError` texts escaped and cut by the seam's `loggable`, the helper of D-80's server names (line ends and other unprintable characters escaped as in a Python literal, at most 128 characters, then `...`), since the toolbox logs a `ToolError` message verbatim (`src/draive/tools/toolbox.py:729-733` at 28274e28) and a line break in the URI could forge log lines; four texts, a failed skill read, a failed file read, a failed result of a file read and a file of no skill read in the session (`src/draive/mcp/skills/client.py:1059-1061`, `1086-1088`, `1111`, `1126-1129`, `src/draive/mcp/extensions.py:329`, `409-416` and `tests/test_mcp_skills_tools.py:387-396` at 28274e28, commit 28274e28 "Escape model-given skill URIs in the errors of the skills tools"). Amends FR-36; C-12, on the unknown-server text, stays unresolved.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | user, 2026-12-18; applied by main agent                                      | 2026-12-18 |

## Context and scope

### The extension as found

- SEP-2640 (Skills Extension), Extensions Track, created 2026-04-23, is Final, merged on 2026-09-13
    ([R-3](#references); [R-6](#references), per WebExplorer).
- The extension itself is at the **Beta** stage, "destination not yet stated"; Beta admits "Any
    change, with breaking changes expected to be rare" ([R-1](#references)). The repository README
    says "The extension is at the Beta stage of the extension lifecycle" and "A Beta revision may
    make breaking changes, so the same identifier can name different content after a new revision
    ships" ([R-9](#references)). It is not Experimental and not draft. Its normative files are
    `specification/beta/skills.mdx` and `schema/beta/schema.ts` of `modelcontextprotocol/ext-skills`
    ([R-4](#references), [R-5](#references)).
- The extension is "written against base protocol revision `2026-07-28`" or later
    ([R-5](#references)).
- Extensions "are always disabled by default and require explicit opt-in from the developer, at
    every stage" ([R-1](#references)). A Beta extension that breaks compatibility adds or increments
    a `revision` string in its settings; "An absent `revision` means the initial revision, and a
    peer that receives a `revision` it does not know should not enable the extension"
    ([R-1](#references)). The skills schema defines no `revision` ([R-4](#references)).
- When only one side supports an extension, the supporting side falls back to core protocol behavior
    or rejects the request ([R-1](#references)); the base protocol says "the supporting party
    **MUST** either revert to core protocol behavior or reject the request with an appropriate
    error" ([R-12](#references), per WebExplorer; the overview adds "if the extension is
    mandatory").
- Declaration: the server declares `resources` and
    `"extensions": {"io.modelcontextprotocol/skills": {...}}`; "Servers that declare this extension
    **MUST** implement `skills/list` and `skills/get`. Skill files are served through
    `resources/read`." The optional `directoryRead` setting "indicates support for
    `resources/directory/read` and defaults to `false`. An empty extension object indicates support
    without directory reading. Clients issue `skills/list` and `skills/get` only after observing the
    server's declaration." ([R-2](#references)).
- Methods ([R-4](#references), `schema.ts`; [R-2](#references) examples):
    - `skills/list`, a paginated request; its result has `skills` and is cacheable (`ttlMs`,
        `cacheScope`).
    - `skills/get` with `params.uri`; its result has `skill` and is cacheable.
    - `resources/directory/read` with `params.uri` and an optional cursor; its result has `resources`,
        child directories with `mimeType: "inode/directory"`, "Directory URIs have no trailing slash";
        "Clients MUST NOT call resources/directory/read against a server that has not declared
        directoryRead: true" ([R-5](#references), per WebExplorer).
    - No notification is defined ([R-4](#references), per WebExplorer: absent, not proven absent).
- The manifest: `Skill` requires `frontmatter`, `resources`, `uri`; `frontmatter` holds at least
    `name` and `description` plus any other key; `resources` is `SkillResource[] | "dynamic"`;
    `SkillResource` requires `digest`, `size`, `uri` ([R-4](#references), `schema.ts` and
    `schema.json`). A manifest "MUST include SKILL.md and every supporting file, with each file's
    URI, SHA-256 digest, and byte size" ([R-5](#references), per WebExplorer). Keys the extension
    defines in `_meta` use the prefix `io.modelcontextprotocol.skills/` ([R-4](#references)).
- Errors: an unknown skill or file, or an invalid directory URI, gets `-32602`; an internal failure
    `-32603`; a digest or frontmatter mismatch is a host-side condition, not a protocol error
    ([R-2](#references), per WebExplorer).
- Rules on hosts, each quoted from [R-5](#references) per WebExplorer: "Hosts MUST NOT assume name
    uniqueness."; "Hosts MUST NOT treat an empty or partial listing as proof that a server has no
    skills."; "In all cases, hosts MUST NOT use the unverified content."; "Hosts MUST NOT allow
    MCP-served skill content to cause host-side code execution without explicit per-skill user
    approval."; "Hosts MAY decline" dynamic skills; hosts "MUST support skills up to these limits
    and MAY support larger skills".
- "Hosts MUST NOT retrieve a skill's files ahead of need, whether on connection, on listing, or at
    approval" ([R-3](#references), Integrity and verification; [R-2](#references) words it
    "including on connection, listing, or approval", per WebExplorer).
- "A host is *acting on* a skill from the moment it loads the skill's `SKILL.md` into the model's
    context until, at the earliest, that `SKILL.md` leaves context ... For the whole of that window
    the host holds the entry from which it loaded the skill"; reads resolve only to URIs of that
    entry, and "a cached file whose digest matches the current entry can be served without fetching
    it again" ([R-3](#references), Integrity and verification).
- Rules on servers, from [R-5](#references) per WebExplorer: "Every skill MUST contain a SKILL.md
    file at its root."; its `mimeType` "**SHOULD** be `text/markdown`"; "A server MUST answer for
    every skill it serves, whether or not that skill appears in its skills/list result."; "Servers
    SHOULD NOT exceed 512 files or 16 MiB per skill, including SKILL.md."; servers "SHOULD use the
    `skill://` scheme, but MAY use another scheme", and "Hosts MUST NOT identify a resource as a
    skill solely by its URI scheme"; "Skill identity consists of the originating server's identity
    and the skill URI."
- The Agent Skills format: `name` required, at most 64 characters, lower-case letters, digits and
    hyphens, not starting or ending with a hyphen, no `--`, matching the parent directory;
    `description` required, 1 to 1024 characters; optional `license`, `compatibility` (at most 500
    characters), `metadata` (string to string), `allowed-tools` (experimental); progressive
    disclosure loads name and description at startup, the body on activation and files as needed
    ([R-8](#references), per WebExplorer).

Read from the text of SEP-2640 as fetched ([R-3](#references); the SEP is Final and "preserved as a
historical record", so later changes are not in it):

- URIs: "Servers SHOULD use the `skill://` URI scheme, under which the resource URI has the form:
    `skill://<skill-path>/<file-path>`"; the root directory is `skill://<skill-path>` without a
    trailing slash; "The final segment of `<skill-path>` MUST equal the skill's `name`"; preceding
    segments are a server-chosen prefix (Skill URIs). Relative references in `SKILL.md` resolve
    against the skill root (Reading).
- "A client that does not implement this extension sees `skill://` resources as ordinary resources,
    which they are." (Backward compatibility); "Directory resources need not appear in
    `resources/list`; they are addressable whether listed or not." (Directory listing).
- `"resources": "dynamic"` is set "when a skill's content is generated dynamically"; "an entry with
    no `resources` at all, or with any value other than an array or `"dynamic"`, is invalid, and
    hosts MUST NOT load it" (Skill entries).
- On a digest mismatch "hosts MUST NOT use the unverified content; to recover from staleness, call
    `skills/get` for that skill (or `skills/list` to refresh the catalog)"; "Hosts MUST NOT treat a
    digest match as a security boundary"; after fetching a `SKILL.md`, "hosts MUST parse its YAML
    frontmatter and compare it field-by-field against the entry's `frontmatter`. Any discrepancy
    MUST be treated as a verification failure equivalent to a digest mismatch, and the skill MUST
    NOT be loaded." (Integrity and verification).
- Limits: 512 entries of `resources`, `SKILL.md` included, and 16 MiB (16,777,216 bytes) as the sum
    of `size`; "Hosts MUST support skills up to and including these limits, and MAY support larger
    ones. Servers SHOULD NOT serve a skill that exceeds either limit"; a host declining a skill on
    this basis "SHOULD tell the user why" (Limits).
- "reading a `SKILL.md` via `resources/read` does not by itself activate the skill"; a skill is
    activated only by the host's own skill-loading path that verifies it (Reading).
- The non-normative Implementation Guidelines sketch a host: a registry keyed by originating server
    and `SKILL.md` URI, "never by name", built from listings without fetching files; the name,
    description and identity of each enabled skill surfaced "in the model's context"; a
    `read_skill(server, uri)` tool as the only activation path; a general
    `read_resource(server,   uri)` tool for supporting files, or a virtual mount per server that
    "MUST NOT be populated by fetching the skill's files in advance" (Hosts: End-to-End
    Integration).

Two lookups (round 2 and round 3, [R-5](#references), [R-11](#references), [R-12](#references), per
WebExplorer) found no normative answer on the bytes hashed for a `text` content (the spec says only
"raw bytes"; the conformance client hashes the text as UTF-8), on listing skill files in
`resources/list` (no requirement found; the conformance server checks look for `SKILL.md` there
first), or on answering `skills/list` from a client not declaring the extension (the base protocol
lets the supporting side "either revert to core protocol behavior or reject the request"). D-13,
D-18 and D-14 decide them. The SEP leaves open whether `skills/get` results carry `ttlMs` and
`cacheScope`; the current schema (`GetSkillResult extends CacheableResult`) and [R-2](#references)
("List and get results **MUST** include `resultType: "complete"`, `ttlMs`, and `cacheScope`")
require them, and bind ([C-6](#conflicts-between-sources)).

### The current system

- `Skill` is eager: `Skill.from_directory` reads every regular file below the root, `SKILL.md`
    included, into a `SkillResource` with `ResourceContent` at load time
    (`src/draive/skills/types.py:268-285`); `ResourceContent` keeps the bytes base64-encoded
    (`src/draive/resources/types.py:213`). No size limit applies.
- The frontmatter is parsed by the module-level `ParsedFrontmatter`
    (`src/draive/skills/types.py:436`, not exported from `draive`) through
    `ParsedSkillFile.from_file` (`types.py:456-508`, used by `tests/test_core_misc_s18.py:18`, `78`,
    `83`), which uses `yaml.safe_load` (`types.py:486`), with the Agent Skills name, description and
    compatibility checks (`types.py:400-427`); unknown keys are dropped (`types.py:492-498`).
    `Skill` keeps `name`, `description` and `instructions` as fields and folds `metadata`,
    `license`, `compatibility`, `allowed-tools` and `skill_source` into one flat `meta`
    (`types.py:290-301`), so the frontmatter's `metadata` map cannot be told apart from the other
    keys afterwards. `Skill.of` validates neither name nor description (`types.py:180-217`) and
    needs no `SKILL.md` resource.
- `Skill.resources_tool()` builds one tool, `read_resource` by default, that returns UTF-8 text for
    textual media types and `ResourceContent` otherwise (`types.py:361-397`). A missing or invalid
    path raises `SkillResourceMissing` or `ValueError` (`types.py:310-340`, `514-527`), which the
    toolbox reports to the model by type name only (`src/draive/tools/toolbox.py:704-714`,
    `743-749`).
- The only runtime consumer is `Agent.from_skill`: the `SKILL.md` body becomes the agent's
    instructions and the resources tool joins its toolbox (`src/draive/agents/agent.py:428-435`). No
    catalog of skills is presented to any model. A later tool with the same name replaces an earlier
    one in a `Toolbox` (per CodeExplorer: `src/draive/tools/toolbox.py:109`, `463-491`), so two
    skills' `read_resource` tools collide.
- `draive.mcp` does not touch skills (per CodeExplorer: no match of `skill` in `src/draive/mcp`).
    The Claude Code integration disables bundled skills (`src/draive/claude/launch.py:649` at
    6d88d83) and loads skills only from configured plugin directories
    (`src/draive/claude/config.py:707-708`, `802` at 6d88d83); the Codex integration disables its
    skill features (`src/draive/codex/config.py:810`, `836`). Nothing in draive writes skill
    directories or executes skill files (per CodeExplorer).
- At 4fa0d24 the tools bridge starts only when the run's toolbox has a tool
    (`src/draive/claude/agent.py:550-562`) and serves
    `MCPServer(name=TOOLS_SERVER_KEY, tools=toolbox)` (`src/draive/claude/tools.py:136`). Since
    FR-59 it starts when the run's toolbox has a tool or its configuration has a skill
    (`src/draive/claude/agent.py:454`, `557` at 6d88d83) and serves both
    (`src/draive/claude/_bridge.py:65-68` at 6d88d83). A run without plugin directories gets
    `--disable-slash-commands` (`src/draive/claude/launch.py:871-880` at 6d88d83).
    `ClaudeCodeConfig` is a haiway `Configuration` (`src/draive/claude/config.py:613`), which a
    `ConfigurationRepository` stores and loads
    (`.venv/lib/python3.15/site-packages/haiway/helpers/configuration.py:266-283`).
- Documentation: `docs/guides/Skills.md` (nav at `mkdocs.yml:107`) states "Unknown top-level
    frontmatter fields raise an error" (`docs/guides/Skills.md:55`), which the code contradicts
    (`types.py:492-498`; [C-3](#conflicts-between-sources)).
- Tests of skills: `tests/test_skills.py`, `tests/test_skills_types_hardening.py`,
    `tests/test_core_skills_symlinked_paths.py`, three tests of `tests/test_core_misc_s18.py`, and
    `tests/test_agents.py:370-386` (per CodeExplorer).
- TDS-001 version 0.12 keeps its extension seam private to `draive.mcp`
    ([TDS-001 Extensions](TDS-001-mcp-core.md#extensions), TDS-001 D-72): `MCPServer` derives the
    skills extension from its `skills` (TDS-001 FR-153, FR-154), and `MCPClient` declares the
    extension a wrapper class carries when that class is passed in `extensions` (TDS-001 FR-173). An
    `MCPClient` is entered at most once (TDS-001 FR-172). Entering an `MCPServer` returns its
    serving state (TDS-001 FR-131), which its endpoint reads from the host context (TDS-001 FR-114).
    TDS-001 FR-16 sets the cache fields on five core methods only; TDS-001 FR-17 caches only
    `tools_fetch` and `resources_list`; TDS-001 FR-18 serves single pages; `MCPClient.__aenter__`
    returns only `ResourcesRepository` and `ToolsProvider` states.

### In scope

- Serving draive skills from `MCPServer(skills=...)`: declaration, `skills/list`, `skills/get`,
    directory reads and skill files through `resources/read`, prepared on entering the server (D-11,
    D-12, D-23, D-37).
- Consuming remote skills through `MCPSkillsClient`: declaration, listing, loading by URI, caching,
    verification, dynamic skills, and the skills tools with search (D-10, D-11, D-19, D-21).
- The lazy `Skill`, `Skill.of`, and the migration of every caller (D-9, D-15).
- Serving `ClaudeCodeConfig.skills` over the Claude Code tools bridge (D-26), shipped although the
    live check of FR-61 fails on Claude Code 2.1.348 and documented as without effect there (D-64).

### Non-goals

- MCP Tasks (D-6).
- Executing skill scripts, or granting the tools named by `allowed-tools` (FR-32).
- Approval flows: draive executes no skill content, so the extension's per-skill approval for
    execution never applies.
- Codex: its integration does not use `draive.mcp` (TDS-001) and keeps its skill features off
    (`src/draive/codex/config.py:810`, `836`).
- Presenting local skills in the catalog tool: D-10 covers remote skills, which the tools address by
    server and URI.
- Editing TDS-001 (D-1); its changes are listed below for its owner to apply.

### Required from TDS-001

The complete list of changes this specification needed in TDS-001 and in the Claude Code bridge it
specifies (D-11, D-12, D-26, D-27). TDS-001 v0.9 applied every item as its D-64; the table is kept
as the record of what was required. Bare requirement IDs in the first four columns are TDS-001
v0.9's; TDS-002's are written `TDS-002 FR-n`. The last column names what applies each row in TDS-001
version 0.12, where D-69 (entering the server instead of a lifespan), D-72 (no explicit extensions)
and D-77 (no `close_timeout`) changed RQ-1, RQ-7, RQ-9 and RQ-11:

| ID    | TDS-001 text                                                     | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | New acceptance                                                                                                                              | Applied as (TDS-001 v0.12)                                                                |
| ----- | ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| RQ-1  | [`MCPServer`](TDS-001-mcp-core.md#mcpserver) constructor, FR-154 | Add `skills: Iterable[Skill] = ()` after `tools`. Raise `ValueError` for two skills with one name, a skill file URI equal to the URI of a `Resource` in `resources`, or an `extensions` entry with identifier `io.modelcontextprotocol/skills` while `skills` is not empty. Behavior per TDS-002 FR-1 to FR-17.                                                                                                                                                                                 | Two skills named `a` raise `ValueError`; a `Resource` at `skill://a/SKILL.md` next to skill `a` raises `ValueError`.                        | Interfaces, `MCPServer` constructor; FR-154 (D-64; the `extensions` check gone with D-72) |
| RQ-2  | FR-57                                                            | `resources: {}` exactly when the server has a resource, a template or a skill.                                                                                                                                                                                                                                                                                                                                                                                                                  | Given only skills, `capabilities` holds `"resources": {}` and `extensions` holds `io.modelcontextprotocol/skills`.                          | FR-57 (D-64)                                                                              |
| RQ-3  | FR-53                                                            | Skill files (`skill://<name>/<path>`) are exact-match resources read before templates, and are not listed in `resources/list` or `resources/templates/list` (TDS-002 FR-9, D-18).                                                                                                                                                                                                                                                                                                               | `resources/list` of a server with only skills is empty; `resources/read` of `skill://a/SKILL.md` returns the file.                          | FR-53 (D-64)                                                                              |
| RQ-4  | FR-54                                                            | A skill file is sent as `TextResourceContents` when its bytes decode as UTF-8 and as `BlobResourceContents` otherwise, whatever its media type; `SKILL.md` has `mimeType` `text/markdown` (TDS-002 FR-9, D-13).                                                                                                                                                                                                                                                                                 | A skill file of bytes `0xE9` with `text/plain` is sent as a blob.                                                                           | FR-54 (D-64)                                                                              |
| RQ-5  | FR-153 (FR-66, FR-69, FR-87)                                     | The server registers the skills extension it derives: settings `{"directoryRead": true}` (FR-66), methods `skills/list`, `skills/get` and `resources/directory/read` (FR-69), `unsupported="core"` (FR-87), so a client not declaring it gets `-32601` for those methods (TDS-002 FR-11, FR-12).                                                                                                                                                                                                | A client not declaring the extension gets `-32601` for `skills/list` and the file for `resources/read`.                                     | FR-153 (D-64, D-72)                                                                       |
| RQ-6  | FR-16                                                            | No change: the extension sets `ttlMs` `0` and `cacheScope` `"private"` on its own results (TDS-002 FR-8).                                                                                                                                                                                                                                                                                                                                                                                       | —                                                                                                                                           | — (FR-16 unchanged)                                                                       |
| RQ-7  | FR-131, FR-132                                                   | Entering the server as a haiway `Disposable` prepares the skills' entries (TDS-002 FR-17) and returns the serving state holding them; a failure propagates from the entering and returns no serving state (as applied, D-53; v0.9 required the same of `MCPServer.lifespan()` after its disposables, with the lifespan states of FR-132).                                                                                                                                                       | Given a skill whose loader fails, entering the server raises the loader's exception (TDS-001 FR-131).                                       | FR-131 (D-69, D-86): prepared on entering the server; FR-132 withdrawn                    |
| RQ-8  | [`MCPClient`](TDS-001-mcp-core.md#mcpclient) members             | Add the row `identifier`, a read-only property `-> str` over today's instance attribute: the routing name of FR-62, the `identifier` argument or a generated UUID (D-27; `src/draive/mcp/client.py:192`, `297`).                                                                                                                                                                                                                                                                                | `MCPClient.streamable_http("docs", url=u).identifier == "docs"`.                                                                            | Interfaces, `MCPClient` `identifier` row (D-64)                                           |
| RQ-9  | FR-82                                                            | The bridge serves `MCPServer(name="draive", tools=toolbox, skills=config.skills, ...)` "for each run with draive tools or skills" (TDS-002 FR-59), the bridge `grace` going to uvicorn (as applied, D-53; v0.9 passed it as `close_timeout=grace`).                                                                                                                                                                                                                                             | Given skills and no tools, the `mcpServers` of the run's `initialize` control request hold the `draive` entry (v0.9: the run's `mcp.json`). | FR-82 (D-85), without `close_timeout` (D-77)                                              |
| RQ-10 | FR-116, FR-117                                                   | The `draive` server entry and the bridge lifecycle apply to a run with draive tools or skills; `ClaudeCodeToolsBridge.serve` takes the skills next to the toolbox (TDS-002 FR-58, FR-59).                                                                                                                                                                                                                                                                                                       | Given neither tools nor skills, no bridge starts and no `draive` entry is written.                                                          | FR-116, FR-117 (D-64)                                                                     |
| RQ-11 | FR-129                                                           | A failure of the skill entries' preparation in the bridge's lifespan startup is a startup failure: `ClaudeCodeUnavailable`, chained (TDS-002 FR-17).                                                                                                                                                                                                                                                                                                                                            | Given a skill whose loader fails, the run raises `ClaudeCodeUnavailable` before Claude Code is launched.                                    | FR-129 (D-64): a failure of entering the bridge's host context (FR-161)                   |
| RQ-12 | FR-90                                                            | The negotiation pins `MCP_SDK_GENERATION=v2` and `MCP_PROTOCOL_NEGOTIATION=auto` apply to a run with skills and no tools (FR-90 of v0.9 reads "draive tools or skills"); the launch of a run with skills keeps `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1`, omits `--disable-slash-commands` when the live check of TDS-002 FR-61 shows that the flag hides skills the bridge serves, and otherwise gets it as every run does, exactly when no plugin directory is configured (TDS-002 FR-60, D-53). | Given skills and no tools, the environment holds both pins; otherwise per TDS-002 FR-60.                                                    | FR-90 (D-64)                                                                              |

The client side uses `MCPClient.request`, `MCPClient.description`, `MCPClient.identifier` and the
`extensions` parameter, which since D-43 takes the wrapper classes (TDS-001 FR-173, a core change
TDS-001 made for D-78 rather than for a row above). `ClaudeCodeConfig` gains `skills` (TDS-002
FR-58), a change to `draive.claude` outside TDS-001's tables.

### Assumptions and risks

| ID  | Assumption                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Risk if it fails                                                                                                                                                                                                       |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A-1 | Resolved by D-27: `MCPClient.identifier` is kept (TDS-001 Interfaces, `MCPClient`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | —                                                                                                                                                                                                                      |
| A-2 | Servers using a scheme other than `skill://` keep the same layout: `SKILL.md` at the root and files below it ([R-3](#references) describes only `skill://`).                                                                                                                                                                                                                                                                                                                                                                                                           | Their valid skills are skipped as invalid by FR-52.                                                                                                                                                                    |
| A-3 | The Beta extension keeps its wire format; a breaking change adds a `revision` ([R-1](#references), [R-9](#references)).                                                                                                                                                                                                                                                                                                                                                                                                                                                | An unannounced change breaks interoperability; an announced one disables the client side (FR-22) until updated.                                                                                                        |
| A-4 | The pinned Claude Code declares the Skills extension, lists, activates and reads skills of an HTTP MCP server, and `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS` does not hide them (Claude Code listed as beta, [R-7](#references), per WebExplorer). Failed on 2.1.346 (no declaration, no `skills/list`; [R-13](#references), D-55) and on 2.1.348 in the live check of FR-61: Claude Code declared only `io.modelcontextprotocol/tasks` although the bridge advertised the skills extension, and sent no `skills/list` and no `resources/read` ([R-14](#references), D-58). | Skills of `ClaudeCodeConfig` never reach the model: on 2.1.348 the bridge serves them and Claude Code ignores them. They ship anyway, documented as without effect, and FR-61 is re-run on Claude Code updates (D-64). |
| A-5 | `--disable-slash-commands` does not hide skills the bridge serves. Holds on 2.1.348: the flag hides nothing the bridge serves, because Claude Code never reaches the bridge's skills with or without it ([R-14](#references), D-58); not yet observable on a version that uses them.                                                                                                                                                                                                                                                                                   | A run with skills omits the flag (FR-60), which also re-enables Claude Code's built-in slash commands for that run.                                                                                                    |
| A-6 | Nobody stores a `ClaudeCodeConfig` holding skills, and nothing needs the JSON specification of `ClaudeCodeConfig`. A field whose type has no JSON specification leaves the class without one (`.venv/lib/python3.15/site-packages/haiway/attributes/state.py:377-391`); a probe of a `Configuration` with such a `Sequence` field found `to_json` and `from_json` working without skills and `to_json` raising `ValueError` with one (FR-58; D-45).                                                                                                                    | A configuration with skills cannot be stored as JSON; JSON schema of `ClaudeCodeConfig` is not available.                                                                                                              |
| A-7 | Servers serve skills whose files fit in the client's memory: the client accepts any size (D-17) and keeps every verified file as long as the wrapper lives (D-25, D-39).                                                                                                                                                                                                                                                                                                                                                                                               | A server with large skills makes the client hold their bytes until the wrapper and the skills it built are released; no limit applies (FR-29, FR-55).                                                                  |

### Conflicts between sources

| ID   | Conflict                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | How this document records it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| C-1  | The project leaves experimental protocol features off (TDS-001 D-5) while the user asked for skills over MCP; the extension is Beta, not Experimental ([R-1](#references)), and can still break ([R-9](#references)).                                                                                                                                                                                                                                                            | Resolved by D-8.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| C-2  | New features are on by default (D-4), while MCP says extensions "are always disabled by default and require explicit opt-in from the developer, at every stage" ([R-1](#references)).                                                                                                                                                                                                                                                                                            | Resolved by D-8.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| C-3  | `docs/guides/Skills.md:55` says unknown frontmatter keys raise an error; the code drops them (`src/draive/skills/types.py:492-498`), as a test and the changelog confirm (per CodeExplorer: `tests/test_core_misc_s18.py:82`, `CHANGELOG.md:645`).                                                                                                                                                                                                                               | The documentation requirement corrects the guide (FR-41).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| C-4  | The server example of [R-2](#references) answers with `ttlMs` `300000` and `cacheScope` `"public"`; D-3 fixes `0` and `"private"` on the server.                                                                                                                                                                                                                                                                                                                                 | D-3 binds; the example is not normative.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| C-5  | The decision log of `ext-skills` says dynamic skills omit `resources`; the specification and schema require `"resources": "dynamic"` ([R-4](#references), [R-5](#references), per WebExplorer).                                                                                                                                                                                                                                                                                  | The specification and schema bind.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| C-6  | SEP-2640 leaves open whether `skills/get` results carry `ttlMs` and `cacheScope` ([R-3](#references)); the schema and [R-2](#references) require them on list and get results.                                                                                                                                                                                                                                                                                                   | The schema binds; the SEP is a historical record. FR-8 covers both.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| C-7  | D-11 allows no client-side TDS-001 change, but `MCPSkillsClient` needs the client identifier (FR-30, FR-35), and TDS-001 v0.8 listed no `identifier` member of `MCPClient` while the current code has one as a plain instance attribute (`src/draive/mcp/client.py:285`, `297`).                                                                                                                                                                                                 | Resolved by D-27: kept; RQ-8 added the row, applied in TDS-001 v0.9 and kept in v0.12.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| C-8  | The user preferred allowing skill files "only if the skill is used", else listing them (D-18); a stateless server cannot know whether a skill is used, and the extension requires no listing. The conformance server check reports `SKILL.md ... is not listed in resources/list` ([R-11](#references), non-normative).                                                                                                                                                          | Applied as not listed (D-18, FR-9); the conformance report is a known deviation (Unverified).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| C-9  | D-22 hashes on the event loop, against "Never block the event loop with synchronous long-running operations" (`AGENTS.md`, Concurrency & Async).                                                                                                                                                                                                                                                                                                                                 | Recorded as a deliberate exception (D-22, NFR-2).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| C-10 | D-77 answers the parse cost with "one parse", while a remote `Skill.instructions()` parses `SKILL.md` twice: its loader verifies the file with `ParsedSkillFile.with_values` (FR-27) and `instructions()` parses it again with `ParsedSkillFile.from_file` (FR-49; `src/draive/skills/types.py:604-608` at 7351572); handing the verifying parse to `instructions()` would change the public `SkillLoading` interface.                                                           | Recorded as a known residual of D-77 (b): about 0.4 s per parse of the worst frontmatter accepted, so about 0.8 s on the event loop per call ([Unverified](#unverified)); `read_skill` parses once (FR-35). Kept by D-82 as a documented limitation, which the skills guide states (`docs/guides/Skills.md`, Consuming Skills).                                                                                                                                                                                                                                                                              |
| C-11 | The brief of round 13 says that the cap of D-70 is checked before any full-file work; at 7351572 `ParsedSkillFile.with_values` decodes the whole file as UTF-8 and normalizes the line breaks of the whole body before it checks the frontmatter's size (`src/draive/skills/types.py:894-899`, `945-948` at 7351572). Only the search for the closing line is bounded by the cap, and a file without a closing line within that window is refused before its body is normalized. | [Frontmatter values](#frontmatter-values), FR-10 and FR-27 state the code's behavior: the window, no YAML parse past the cap, no split into lines. Resolved by the SubtaskManager after 7351572: the body is normalized only after the frontmatter passed the size check and was parsed (`ParsedSkillFile.with_values`, test `test_frontmatter_over_the_limit_is_refused_before_its_body_is_normalized` in `tests/test_mcp_skills_server.py`); decoding the whole file as UTF-8 stays before the check, as it validates the content and is linear (0.025 s for a file of 16 MiB, [Unverified](#unverified)). |
| C-12 | FR-36's statement asks for a message naming the server and the URI for every invalid argument; the unknown-server text of D-80 names the server and no URI, as the text before it did (`src/draive/mcp/skills/client.py:1080-1091` at 7ba18d54).                                                                                                                                                                                                                                 | Not resolved: round 15 is behavior-preserving and records the text as found (D-80); FR-36's acceptance checks the server only for that text. D-83 escapes the URI in the other texts of the skills tools and does not touch this one. Narrowing FR-36 for an unknown server, or adding the URI to the text, is a decision not taken.                                                                                                                                                                                                                                                                         |

## Components and responsibilities

| Component               | Module                                                         | Responsibility                                                                                                                                                                         | Requirements                                                                 |
| ----------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Skill model             | `draive/skills/types.py`                                       | The lazy `Skill`, its loaders for directories and memory, verified instructions, the resources tool, the skill exceptions.                                                             | FR-37, FR-48 to FR-51                                                        |
| Skills protocol         | `draive/mcp/skills/types.py`                                   | Private `State` types of skill entries, file entries and the requests and results of the extension's methods; entry validation (D-38).                                                 | FR-6, FR-10, FR-52                                                           |
| Skills server           | `draive/mcp/skills/server.py`                                  | The private server extension `MCPServer` derives from its `skills`: manifests, digests, `skills/list`, `skills/get`, skill files as resources, the skill entries of the serving state. | FR-1 to FR-17                                                                |
| Skills client           | `draive/mcp/skills/client.py`                                  | `MCPSkillsClient`: private extension declaration, listing, loading by URI, caching, verification, held entries, the skills `ToolsProvider`.                                            | FR-20 to FR-36, FR-43 to FR-47, FR-52, FR-54 to FR-57, FR-62, FR-64 to FR-67 |
| Agent integration       | `draive/agents/agent.py`                                       | `Agent.from_skill` over the lazy `Skill`, through a private step.                                                                                                                      | FR-38                                                                        |
| Claude Code integration | `draive/claude/config.py`, `agent.py`, `tools.py`, `launch.py` | `ClaudeCodeConfig.skills`, the bridge serving them, the launch flags.                                                                                                                  | FR-58 to FR-61                                                               |

Every module defining `State` omits `from __future__ import annotations` (NFR-1); public
type-specific helpers are class or static methods (NFR-3).

## Interfaces

All interfaces are asynchronous where they read, bound to the asyncio event loop and haiway context
that created them, and not thread-safe, as in [TDS-001](TDS-001-mcp-core.md#interfaces). Names in
`code` are public exports of `draive` (skill model) or of `draive.mcp` (`MCPSkillsClient`) unless
marked private; every other MCP skills type is private to `draive.mcp` (D-38, FR-42).

### Skill model

```python
class SkillLoading(Protocol):
    async def __call__(self, path: str, /) -> ResourceContent: ...


@final
class SkillResource(State, serializable=True):
    path: str  # normalized relative POSIX path, FR-37
    meta: Meta = Meta.empty


@final
class Skill(State):
    name: str
    description: str
    resources: Mapping[str, SkillResource] | Literal["dynamic"]  # by path, always holding "SKILL.md"; "dynamic" only for remote dynamic skills, FR-28, FR-37
    meta: Meta
    _loading: SkillLoading  # private; set by the constructors below
```

| Member           | Signature                                                                                                                                                        | Behavior                                                                                                                                                                                                                                                                                                                                                                          |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `from_directory` | `async classmethod (path: Path \| str, /) -> Self`                                                                                                               | Reads `SKILL.md` and the directory listing, no other file (FR-48). Raises `SkillLoadingFailed` on file access failures and `ValueError` on an invalid `SKILL.md`, as today (`src/draive/skills/types.py:245-302`).                                                                                                                                                                |
| `of`             | `classmethod (name: str, /, *, description: str, instructions: str, files: Mapping[str, ResourceContent] = {}, meta: Meta \| MetaValues \| None = None) -> Self` | Builds an in-memory skill with a rendered `SKILL.md` (FR-50).                                                                                                                                                                                                                                                                                                                     |
| `has_resource`   | `(path: str, /) -> bool`                                                                                                                                         | `True` exactly when the normalized `path` is a key of `resources` (always `False` for a dynamic skill); reads nothing. Raises `ValueError` for an invalid path, as today (`types.py:342-359`, `514-527`).                                                                                                                                                                         |
| `resource`       | `async (path: str, /) -> ResourceContent`                                                                                                                        | Loads one file through the skill's loader (FR-37), in any state of the skill. Raises `ValueError` for an invalid path; for a path not in `resources`, `SkillResourceMissing` from a local or in-memory skill and `SkillVerificationFailed` reason `"unlisted"` from a remote skill with a file list (D-28, FR-44); and whatever the loader raises (FR-26 to FR-28, FR-34, FR-48). |
| `instructions`   | `async () -> ModelInstructions`                                                                                                                                  | Loads `SKILL.md`, checks its frontmatter against `name` and `description`, returns the body (FR-49).                                                                                                                                                                                                                                                                              |
| `resources_tool` | `(name: str = "read_resource", description: str = <kept from types.py:364-365>) -> Tool`                                                                         | The tool reading one file by relative path (FR-51); over a dynamic skill each returned tool caps its reads at 16 MiB (FR-68).                                                                                                                                                                                                                                                     |

`Skill` is no longer `serializable`: it holds a loader. It holds no mutable state; the loader is
owned by the `Skill` and lives as long as it, and equality compares the loader by identity, so two
`Skill`s built separately are not equal even from one directory (D-45). A loader can be called
concurrently. The loader contract per variant:

- local (FR-48) and in-memory (FR-50): returns the file's content;
- remote with a file list: verifies size and digest (FR-26) and, for `SKILL.md`, the full
    frontmatter (FR-27, D-29) before returning;
- remote dynamic: verifies the full frontmatter of `SKILL.md` (FR-27) and returns other files
    unverified (FR-28); it counts nothing, since the read limit belongs to the activation that owns
    the read window (FR-67, D-45) and to each tool of `resources_tool()` (FR-68, D-49).

### Skill exceptions

| Exception                 | Base             | Attributes                                                                                                                                                            | Raised when                                                                                                                |
| ------------------------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `SkillException`          | `Exception`      | `skill: str` (the skill name, or the skill URI when no name is known)                                                                                                 | Base of all; kept (`src/draive/skills/types.py:35-54`).                                                                    |
| `SkillLoadingFailed`      | `SkillException` | `source: str` (directory path or `<server> <uri>`); constructed as `SkillLoadingFailed(skill, *, source=...)`, as `SkillResourceMissing` is today (`types.py:93-105`) | A file cannot be read: file access failure (kept) or an MCP request failure, chained as `__cause__` (FR-34).               |
| `SkillResourceMissing`    | `SkillException` | `path: str`                                                                                                                                                           | A path not in `resources` of a local or in-memory skill is requested (kept, `types.py:82-105`; D-28).                      |
| `SkillVerificationFailed` | `SkillException` | `source: str`, `reason: Literal["digest", "size", "frontmatter", "unlisted"]`                                                                                         | Loaded content does not match what the skill promised (FR-26, FR-27, FR-44, FR-49).                                        |
| `SkillUnavailable`        | `SkillException` | `source: str`, `reason: Literal["unsupported", "not_served", "invalid"]` (D-32)                                                                                       | A remote skill cannot be obtained: the server does not declare the extension, answers `-32602`, or sends an invalid entry. |

No exception message contains file content, frontmatter values other than the name, or header values
(FR-39).

### `MCPServer` (TDS-001 change)

The constructor of [TDS-001 `MCPServer`](TDS-001-mcp-core.md#mcpserver) takes
`skills: Iterable[Skill] = ()` (D-11), and entering the server as a haiway `Disposable` prepares the
skills' entries and returns them in its serving state (D-12, D-37; TDS-001 FR-131); the TDS-001
changes are listed in [Required from TDS-001](#required-from-tds-001). From the skills the server
derives, with the skills as the one owner of the data:

- the private skills extension, with settings `{"directoryRead": true}` and `unsupported="core"`
    (FR-1, FR-11, FR-12; TDS-001 FR-153),
- the skill files as resources readable through `resources/read` and not listed (FR-9), and
- the entries, prepared on each entering, in the entering task and in a scope of their own (D-62),
    and held by the serving state that entering returns (FR-17).

The constructor raises `ValueError` for two skills with one name, for a skill description holding a
control character other than whitespace (D-72 (b), D-78), for a skill file URI
(`skill://<name>/<path>`) equal to an exact URI of the server (the URI of a `Resource` or of an
argument-less resource template in `resources`), for a skill file URI holding a control, space or
bidirectional character (the characters of D-72 (a), line and paragraph separators included; D-73)
and for a dynamic skill (FR-15, D-59, D-60; TDS-001 FR-154; the docstring of `MCPServer`,
`src/draive/mcp/server.py:141-147` at 7351572). A host context holds at most one `MCPServer` (D-41);
the endpoint of a shadowed one answers 503 (TDS-001 FR-114).

### `MCPSkillsClient`

```python
@final
class MCPSkillsClient:
    def __init__(self, client: MCPClient, /) -> None: ...  # ValueError per FR-66
```

The class carries its extension declaration as a private class attribute, which
`MCPClient.streamable_http(extensions=(MCPSkillsClient,))` reads (FR-20; TDS-001 FR-173).

| Member      | Signature                                                                            | Behavior                                                                                                                                                                                                                                                                                                                           |
| ----------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| constructor | `(client: MCPClient, /)`                                                             | Wraps a client; sends nothing. Raises `ValueError` when the client was not built with `extensions` holding `MCPSkillsClient` (FR-66). The client is owned by the caller, who enters and exits it once (TDS-001 FR-172).                                                                                                            |
| `skills`    | `async () -> Sequence[Skill]`                                                        | The server's listing as lazy skills (FR-21, FR-23, FR-24, FR-52). Raises the `MCPException` of `MCPClient.description` when the client is not entered (FR-21), `MCPTimeout` when the pages of the listing take longer than the client's `request_timeout` together (FR-23), and the `MCPClient` exceptions of `request` otherwise. |
| `skill`     | `async (uri: str, /) -> Skill`                                                       | One skill by its `SKILL.md` URI, listed or not (FR-43). Raises `SkillUnavailable` and the `MCPClient` exceptions of `request`.                                                                                                                                                                                                     |
| `tools`     | `staticmethod (*clients: MCPSkillsClient, skills_limit: int = 100) -> ToolsProvider` | The skills tools of one or more servers: `read_skill`, `read_skill_resource`, and `search_skills` above `skills_limit` (FR-35, FR-47, FR-56); `ValueError` for no client, two clients with one identifier, or `skills_limit` below 1.                                                                                              |

A `Skill` returned by `skills` or `skill` loads its files through the wrapper with the entry it was
built from (FR-46); its `meta` holds `mcp_server` (the client identifier) and `skill_uri` (the
`SKILL.md` URI) besides the frontmatter metadata mapped as `from_directory` maps it
(`src/draive/skills/types.py:290-301`). The wrapper reads the client identifier from
`MCPClient.identifier` (`src/draive/mcp/client.py:297`; D-27). The wrapper owns its caches (FR-24,
FR-55); they live as long as the wrapper and never outlive its client's one connection (D-39).

Each `tools(...)` call returns a new provider owning its own activation registry (FR-62, D-33); the
registry lives as long as that provider instance and persists across its `load()` calls. Two
providers (for example, those of two agents) never share activations or read counts (FR-67). A
provider is meant for one agent or conversation: the docstring of `MCPSkillsClient.tools` states
that callers sharing one provider share its activations and the read counts of dynamic skills
(D-68).

### `ClaudeCodeConfig` (draive.claude change)

`ClaudeCodeConfig` gains `skills: Sequence[Skill] = ()` (FR-58). The tools bridge starts when the
run has a draive tool or a skill and serves both through the server of TDS-001 FR-82 in its own host
context (FR-59; TDS-001 FR-161); `ClaudeCodeToolsBridge.serve` takes the skills next to the toolbox.
A `ClaudeCodeConfig` holding skills cannot be stored in or loaded from a `ConfigurationRepository`,
since `Skill` is not serializable (A-6, D-45).

## Data model

### Wire types

Each type is private to `draive.mcp` (D-38) and mirrors [R-4](#references) under the rules of
[TDS-001](TDS-001-mcp-core.md#rules-for-every-protocol-type) (D-44): every received object is
decoded with `from_json(..., ignore_extra=True)`, or the mapping form with `ignore_extra=True`, so
unknown members such as an entry's `_meta` are dropped; an optional member is
`T | Missing = Missing` so that encoding omits it; and `T | None` appears only where the wire value
is `null`. The file and manifest types below have no optional field: [R-4](#references) requires
every member they keep. The optional `cursor` of a request and `nextCursor` of a result are
`str | Missing = Missing`, and the cache fields of results are typed as TDS-001 types them. A
listing is decoded entry by entry, so one invalid entry is skipped alone (FR-52).

| draive type               | Schema interface                     | Fields and restriction                                                                                                                                                                                         |
| ------------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MCPSkillFile`            | `SkillResource`                      | `uri: str`, `digest: str` (`sha256:` + 64 lower-case hex), `size: int` (≥ 0).                                                                                                                                  |
| `MCPSkillManifest`        | `Skill` with `resources` an array    | `uri: str`, `frontmatter: Mapping[str, BasicValue]`, `resources: Sequence[MCPSkillFile]`; the derived property `root: str` is `uri` without its final `SKILL.md`, the slash ending the root kept (D-81).       |
| `MCPDynamicSkillManifest` | `Skill` with `resources` `"dynamic"` | `uri: str`, `frontmatter: Mapping[str, BasicValue]`, `resources: Literal["dynamic"]` (the tag); the derived property `root: str` is `uri` without its final `SKILL.md`, the slash ending the root kept (D-81). |
| `MCPSkillEntry`           | `Skill`                              | `MCPSkillManifest \| MCPDynamicSkillManifest`, discriminated by `resources` (an array or the tag `"dynamic"`); anything else is invalid (FR-52).                                                               |

`frontmatter` holds `name` and `description` as strings in both variants (FR-52). `_meta` of an
entry is ignored. The extension identifier `"io.modelcontextprotocol/skills"` is a private constant
of `draive.mcp` (D-38).

### Frontmatter values

The normalization of D-30, used by FR-10 on the server and FR-27 on the client. The frontmatter is
the YAML between the `---` lines of `SKILL.md`, parsed with `yaml.safe_load` as today
(`src/draive/skills/types.py:486`; `ParsedSkillFile.with_values`,
`src/draive/skills/types.py:876-892` and `922-930` at 2cb0a1a, D-69); it has to be a mapping. A
frontmatter whose YAML holds an anchor (`&name`) or an alias (`*name`) anywhere, used or not, has no
JSON value. Anchors and aliases are those the YAML parser reports as such, so `&` and `*` inside a
scalar (`description: R&D *draft*`) are neither; they are found before any value is built from an
alias, so no alias is expanded (D-65). A frontmatter larger than 65,536 bytes has no JSON value and
is not parsed: its size is the number of UTF-8 bytes of the text between the `---` lines as parsed,
each line break turned into `\n` and without the break ending its last line, so exactly 65,536 bytes
is parsed (D-70; `src/draive/skills/types.py:889-893`, `905-930` at fae116f). The closing `---` line
is searched only within the 131,079 characters (2 × 65,536 + 7) that follow the opening line, the
most a frontmatter of 65,536 bytes takes as text: two characters per byte with `\r\n` breaks, its
last break and a closing line of five characters; a `SKILL.md` without a closing line within them
has no JSON value and is not parsed, and the file is never split into lines (D-77). A frontmatter
nesting nodes deeper than 8 has no JSON value and is refused while it is parsed, before the node
past the limit is composed: every node counts, scalars included, and the root mapping is at depth 1,
so `x: [[[[[[a]]]]]]` (the root mapping, six lists and the string) nests 8 and one list more nests
9; the fields of the Agent Skills format nest 3 at most, a string of the `metadata` map (D-77,
superseding D-75's depth; `src/draive/skills/types.py:866-906`, `911-949`, `956-992` at 7351572).
Line breaks are turned into `\n` as before (FR-49). These rules apply wherever this normalization
does (FR-10, FR-27) and nowhere else: FR-49's check of name and description and
`Skill.from_directory` parse as before. Each parsed value maps to a JSON value:

| Parsed YAML value                                                                     | JSON value                                                                                                                 |
| ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| string, boolean, null                                                                 | the same                                                                                                                   |
| integer                                                                               | the same integer                                                                                                           |
| finite float                                                                          | the same number; NaN and infinities have no JSON value                                                                     |
| date (`2026-01-01`)                                                                   | its ISO 8601 string, `date.isoformat()` (`"2026-01-01"`)                                                                   |
| timestamp (`2026-01-01T10:00:00Z`)                                                    | its ISO 8601 string, `datetime.isoformat()` (`"2026-01-01T10:00:00+00:00"`)                                                |
| sequence                                                                              | an array of the mapped items                                                                                               |
| mapping                                                                               | an object of the mapped values; each key mapped as the key row below                                                       |
| mapping key                                                                           | a string key unchanged; an integer, boolean, null or date key as its JSON text (`1` → `"1"`, `true`, `null`) or ISO string |
| anything else (`!!binary`, `!!set`, a float NaN, two keys mapping to one string)      | no JSON value                                                                                                              |
| any value of a frontmatter holding an anchor or an alias (D-65)                       | no JSON value                                                                                                              |
| any value of a frontmatter larger than 65,536 bytes (D-70)                            | no JSON value                                                                                                              |
| any value of a frontmatter whose closing line is not within 131,079 characters (D-77) | no JSON value                                                                                                              |
| any value of a frontmatter nesting nodes deeper than 8 (D-77)                         | no JSON value                                                                                                              |

Two values are equal when they have the same JSON type and equal content: strings by code points,
numbers by numeric value (`1` equals `1.0`), booleans only to booleans, arrays item by item in
order, objects by the same key set and equal values per key.

### Skill state on the client

A remote `Skill` is immutable and bound to one entry (the held entry) for its whole lifetime; it has
no activation state and no read count. `resource(path)` works in any state of the tools, subject to
the file list of the held entry (FR-44); for a dynamic skill no limit applies to it (D-49, FR-28):
the skills tools count the reads of each activation (FR-67), and each tool `resources_tool()`
returns counts its own reads from zero for as long as the tool exists (FR-68). A skill of an
`MCPSkillManifest` has the entry's file list as `resources`; a skill of an `MCPDynamicSkillManifest`
has `"dynamic"` (FR-28). Refreshing a skill (FR-45) builds a new `Skill`.

Activation is a state of the skills tools, kept in the activation registry of one provider (FR-62,
D-33), per pair of server and skill URI; an activation of a dynamic skill also holds its read count
(FR-67, D-45):

| State     | Events and outcome                                                                                                                                                                                                                                                                             |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| inactive  | `read_skill` → `instructions()` succeeds → activated with that skill (a dynamic skill's count holding the bytes of that `SKILL.md`); or it fails → still inactive, failure as a `ToolError` (FR-36). `read_skill_resource` → `ToolError` telling the model to call `read_skill` first (FR-47). |
| activated | `read_skill_resource` → read through the activated skill (FR-44, FR-47), counted for a dynamic skill (FR-67). `read_skill` again → replaced by a new activation when it succeeds, kept when it fails.                                                                                          |

The wrapper keeps the listing and the entries by URI for `ttlMs` (FR-24) and the verified files by
URI and digest (FR-55) as long as it lives; its client connects once (TDS-001 FR-172), so nothing
cached crosses connections (D-39). The listing, the entry and the files of one URI are dropped when
it fails verification (FR-45, D-31).

### Skill entries on the server

The entries belong to a serving state, not to the server: each entering of the server prepares its
own and returns them in a new serving state, and they go with that state when the host context exits
the server (FR-17; TDS-001 FR-131, [Serving state](TDS-001-mcp-core.md#serving-state)).

| Host context holds                                           | Events and outcome                                                                                                                                                                                                        |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| no serving state of the server (before entering, after exit) | Requests are answered 503 (TDS-001 FR-114). Entering → a serving state with prepared entries, or the entering raises (FR-17) and no serving state exists.                                                                 |
| the serving state of another `MCPServer` (shadowed, D-41)    | Requests are answered 503 and logged (TDS-001 FR-114); the shadowed server's entries are never read.                                                                                                                      |
| its serving state                                            | Entries, directory trees and size warnings fixed; `skills/list`, `skills/get`, directory reads answered from them; files read per request (FR-9). Exit → the entries go with the state; entering again prepares new ones. |

## Behavior requirements

FR-18 and FR-19 are not used.

### FR-1 — Server declaration

**Statement:** An `MCPServer` MUST declare `"io.modelcontextprotocol/skills"` in `server/discover`
`capabilities.extensions`, with the settings of FR-12, exactly when it is constructed with at least
one skill.

**Rationale:** Serving is opt-in on the server side by passing skills (D-8); declaring commits the
server to `skills/list` and `skills/get` ([R-2](#references)).

**Acceptance:**

1. Given `MCPServer(name="s", skills=[skill_a])`, when a client sends `server/discover`, then
    `capabilities.extensions` has the key `io.modelcontextprotocol/skills`.
1. Given `MCPServer(name="s")`, then `capabilities.extensions` has no such key.

**Source:** D-8; D-11; [R-2](#references), Capabilities.

**Depends on:** FR-12

### FR-2 — `resources` capability with skills

**Statement:** An `MCPServer` constructed with at least one skill MUST declare `resources: {}` in
`server/discover` capabilities, whether or not it has other resources.

**Rationale:** "A server declaring this extension MUST also declare the `resources` capability"
([R-3](#references)); TDS-001 FR-57 declares it only for resources and templates (D-11 changes it).

**Acceptance:**

1. Given `MCPServer(name="s", skills=[skill_a])` with no `resources`, then `capabilities` contains
    `"resources": {}`.

**Source:** [R-3](#references), Capabilities; D-11.

### FR-3 — Skill URIs

**Statement:** A server MUST serve the file at relative path `p` of the skill named `n` at the URI
`skill://n/p`, so that the skill's URI is `skill://n/SKILL.md`.

**Rationale:** The `skill://` scheme is RECOMMENDED and the last segment of the skill path equals
the name ([R-3](#references), Skill URIs); a draive `Skill` carries no organizational prefix, so the
name is the whole skill path (derived).

**Acceptance:**

1. Given a skill `pdf-processing` with files `SKILL.md` and `references/FORMS.md`, then its entry
    URI is `skill://pdf-processing/SKILL.md` and its file URIs are
    `skill://pdf-processing/SKILL.md` and `skill://pdf-processing/references/FORMS.md`.

**Source:** [R-3](#references), Skill URIs; derived from `Skill` having no path prefix
(`src/draive/skills/types.py:304-308`).

### FR-4 — `skills/list` on the server

**Statement:** A server with skills MUST answer `skills/list` with every served skill's entry,
sorted by name, in one page without `nextCursor`, and answer a request carrying `params.cursor` with
`-32602`.

**Rationale:** Single pages (TDS-001 D-21, TDS-001 FR-18) and a deterministic order as for
`tools/list` (TDS-001 FR-48).

**Acceptance:**

1. Given skills `b-skill` and `a-skill`, when `skills/list` is received, then `skills` lists
    `a-skill` then `b-skill` and the result has no `nextCursor`.
1. Given the same server, when `skills/list` carries `cursor` `"x"`, then the answer is `-32602`.

**Source:** [R-4](#references) (`ListSkillsResult`); TDS-001 FR-18, FR-48; D-2.

**Depends on:** FR-6, FR-8, FR-11, FR-17

### FR-5 — `skills/get` on the server

**Statement:** A server with skills MUST answer `skills/get` whose `params.uri` equals the URI of a
served skill with `{"skill": <entry>}`, and answer any other `params.uri`, a missing `uri` or a
`uri` that is not a string with `-32602`.

**Rationale:** "Unknown skill/file ... JSON-RPC `-32602`" ([R-2](#references)); the result carries
no cursor ([R-3](#references)).

**Acceptance:**

1. Given skill `a-skill`, when `skills/get` has `uri` `skill://a-skill/SKILL.md`, then the result's
    `skill.uri` is that URI.
1. When `uri` is `skill://a-skill/references/x.md`, `skill://other/SKILL.md`, absent, or `5`, then
    the answer is `-32602`.

**Source:** [R-2](#references), errors table; [R-4](#references) (`GetSkillResult`).

**Depends on:** FR-6, FR-8, FR-11, FR-17

### FR-6 — Manifest of a served skill

**Statement:** The entry of a served skill MUST carry `resources` as an array with one file entry
per key of the skill's `resources`, `SKILL.md` included, sorted by path, each with the URI of FR-3
and the digest and size of FR-7.

**Rationale:** A manifest "MUST include SKILL.md and every supporting file, with each file's URI,
SHA-256 digest, and byte size" ([R-2](#references)); the order makes results reproducible.

**Acceptance:**

1. Given a skill with files `SKILL.md`, `b.md` and `a/c.md`, then its entry's `resources` URIs are,
    in order, `skill://n/SKILL.md`, `skill://n/a/c.md`, `skill://n/b.md` (code point order of the
    paths).

**Source:** [R-2](#references), Listing; derived ordering for reproducible results.

**Depends on:** FR-3, FR-7

### FR-7 — Digests and sizes on the server

**Statement:** For each file, a server MUST set `size` to the length in bytes and `digest` to
`sha256:` followed by the lower-case hexadecimal SHA-256 of the bytes the skill's `resource(path)`
returned while the entry was prepared (FR-17).

**Rationale:** "Digests are SHA-256 hashes of an artifact's raw bytes" and `size` covers "the same
bytes that `digest` covers" ([R-3](#references), [R-4](#references)); D-13 serves those bytes so
that a client rebuilds them exactly (FR-9, FR-26).

**Acceptance:**

1. Given a file whose content is the bytes `hello`, then its entry has `size` `5` and `digest`
    `sha256:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824`.

**Source:** [R-3](#references), Integrity and verification; [R-4](#references), `SkillResource`;
D-13.

**Depends on:** FR-17

### FR-8 — Cache fields of skills results

**Statement:** A server MUST set `resultType` `"complete"`, `ttlMs` `0` and `cacheScope` `"private"`
on every `skills/list`, `skills/get` and `resources/directory/read` result it sends.

**Rationale:** "List and get results **MUST** include `resultType: "complete"`, `ttlMs`, and
`cacheScope`" ([R-2](#references)); the values are TDS-001's constants (D-3, C-4, C-6).

**Acceptance:**

1. Given a server with skills, when it answers `skills/list` and `skills/get`, then each result has
    `resultType` `"complete"`, `ttlMs` `0` and `cacheScope` `"private"`.

**Source:** [R-2](#references); D-3 (TDS-001 D-15).

### FR-9 — Skill files through `resources/read`

**Statement:** A server MUST answer `resources/read` of a skill file URI (FR-3), for every client
whether or not it declares the extension, with the bytes the skill's `resource(path)` returns, as
`TextResourceContents` when they decode as UTF-8 and as `BlobResourceContents` otherwise, with
`mimeType` `text/markdown` for `SKILL.md` and the loader's media type for other files, and leave
skill files out of `resources/list` and `resources/templates/list`.

**Rationale:** "Skill files are read via the standard `resources/read` method" and a client without
the extension "sees `skill://` resources as ordinary resources" ([R-3](#references)); D-13 chose
UTF-8 text, else blob, which a client re-encodes to the hashed bytes; D-18 chose not to list skill
files because no normative source requires listing ([R-5](#references), per WebExplorer); the
`SKILL.md` media type "SHOULD be `text/markdown`" ([R-5](#references)).

**Acceptance:**

1. Given a skill with `references/a.md`, when a client not declaring the extension reads
    `skill://n/references/a.md`, then the content is that file's text.
1. Given a file of Latin-1 bytes `0xE9`, then it is served as a blob whose decoded bytes are `0xE9`.
1. When any client reads `skill://n/SKILL.md`, then `mimeType` is `text/markdown`.
1. When `resources/list` is answered, then no listed URI is a skill file URI.
1. When a client reads `skill://n/missing.md`, then the answer is `-32602` (TDS-001 FR-53).

**Source:** [R-3](#references), Reading, Backward compatibility; [R-5](#references); D-11; D-13;
D-18.

**Depends on:** FR-17

### FR-10 — Frontmatter of a served skill

**Statement:** The `frontmatter` of a served entry MUST be the YAML mapping of the skill's
`SKILL.md` normalized per [Frontmatter values](#frontmatter-values), with every key the file holds;
a frontmatter without a JSON value there (a value without one, a YAML anchor or alias, a size above
65,536 bytes, no closing line within 131,079 characters, a nesting deeper than 8 nodes) fails the
preparation of FR-17.

**Rationale:** The frontmatter is "rendered verbatim as a JSON object" and "every other field the
author wrote passes through unchanged" ([R-4](#references)); hosts compare it field by field with
`SKILL.md` ([R-3](#references)). D-30 fixes one normalization for both sides, so a draive client
accepts what a draive server sends. A server refuses frontmatter with anchors or aliases as its
clients do (D-65), and for the same reason one larger than 65,536 bytes (D-70) without parsing it,
as YAML parses at about 2 s per MB on the event loop. Frontmatter nested deeper than 8 nodes fails
with the same `ValueError` as any other invalid frontmatter (D-75, D-77): within the byte cap, flow
lists nested 300 deep took PyYAML 3.25 s and are now refused in 0.040 s, while the slowest
frontmatter accepted, flow lists nesting exactly 8 up to the cap, parses in 0.40 s
([Unverified](#unverified)).

**Acceptance:**

1. Given a `SKILL.md` with `name`, `description` and an unknown key `x-team: core`, then the entry's
    `frontmatter` has all three keys.
1. Given a `SKILL.md` with `date: 2026-01-01` (a YAML date), then the entry's `frontmatter` holds
    `"date": "2026-01-01"`.
1. Given a `SKILL.md` with `x: !!binary aGk=`, then entering the server raises `ValueError` naming
    the skill.
1. Given a skill whose `SKILL.md` frontmatter holds `x: &a [1]` and `y: *a`, then entering the
    server raises `ValueError` naming the skill and returns no serving state; given the same skill
    in `ClaudeCodeConfig.skills`, the run raises `ClaudeCodeUnavailable` before Claude Code is
    launched (FR-17).
1. Given a skill whose frontmatter holds only an anchor, `x: &a 1`, and no alias, then entering the
    server raises `ValueError`.
1. Given a skill whose frontmatter, under 1,000 bytes, holds a list of 9 strings anchored `&a0` and
    8 lists anchored `&a1` to `&a8`, each of 9 aliases of the list before it (9^9 strings once
    expanded), then entering the server raises `ValueError` within 1 s.
1. Given a skill whose frontmatter holds `description: R&D *draft*`, then entering the server
    succeeds and the entry's `description` is `"R&D *draft*"`.
1. Given a skill whose frontmatter is 65,537 bytes of ASCII (`name`, `description` and an `x-pad`
    key padding it), then entering the server raises `ValueError` naming the skill and the YAML
    parser is never called (`test_frontmatter_over_the_limit_fails_entering_unparsed`).
1. Given the same skill with a frontmatter of exactly 65,536 bytes, then entering the server
    succeeds and the entry's `frontmatter` holds the whole `x-pad` value
    (`test_frontmatter_at_the_limit_is_served`).
1. Given a skill whose frontmatter holds the key `x-deep` whose value is 2,000 `[` followed by 2,000
    `]`, then entering the server raises `ValueError` naming the skill
    (`test_frontmatter_nested_too_deeply_fails_entering`).
1. Given a frontmatter of `name: n`, `description: The n skill.` and `x: [[[[[[a]]]]]]` (8 nodes),
    then `ParsedSkillFile.with_values`, the parse of FR-17, returns `x` as six nested arrays around
    `"a"` (`test_frontmatter_nesting_eight_nodes_is_parsed`); given `x: [[[[[[[a]]]]]]]` (9 nodes)
    instead, it raises `ValueError` saying that nodes nest deeper than 8
    (`test_frontmatter_nesting_nine_nodes_is_refused`).
1. Given a frontmatter padded to 65,536 bytes with any of flow lists nested 300 deep, flow mappings
    nested 300 deep, flow lists of mappings nested 150 deep, a block sequence nested 300 deep or
    block mappings nested 9 deep, then `ParsedSkillFile.with_values` raises `ValueError` saying
    that nodes nest deeper than 8 within 1 s
    (`test_frontmatter_nested_too_deeply_is_refused_at_once`).
1. Given a `SKILL.md` whose frontmatter is 65,536 `\r\n` line breaks (65,536 bytes as parsed), then
    it is parsed (and refused as no mapping); given 65,537 breaks, then `ValueError` says that the
    frontmatter is larger than the limit, and given 65,538, that it is not closed, both without the
    YAML parser being called (`test_frontmatter_of_the_limit_in_crlf_breaks_is_parsed`,
    `test_frontmatter_over_the_limit_in_crlf_breaks_is_refused_unparsed`).

**Source:** [R-4](#references), `Skill.frontmatter`; [R-3](#references), Integrity and verification;
D-30; D-65; D-70; D-75; D-77; `src/draive/skills/types.py:889-893` and
`src/draive/mcp/skills/server.py:315-330` at fae116f; `src/draive/skills/types.py:866-906`,
`911-949`, `956-992`, `src/draive/mcp/skills/server.py:320-334` and
`tests/test_mcp_skills_server.py:515-571` at 7351572.

**Depends on:** FR-17

### FR-11 — Clients not declaring the extension

**Statement:** The skills extension a server registers MUST have `unsupported="core"`, so that
`skills/list`, `skills/get` and `resources/directory/read` from a client not declaring the extension
are answered with `-32601`.

**Rationale:** D-14 chose the core fallback; with `"core"` the extension is inactive for such a
request (TDS-001 FR-87), so its methods are unknown (TDS-001 FR-5); skill files stay readable
(FR-9).

**Acceptance:**

1. Given a server with skills, when a client not declaring the extension sends `skills/list`, then
    the answer is `-32601`.
1. When the same client reads `skill://n/SKILL.md`, then it gets the file.

**Source:** D-14; TDS-001 FR-5, FR-87.

### FR-12 — Directory reads on the server

**Statement:** A server with skills MUST declare the skills settings `{"directoryRead": true}` and
answer `resources/directory/read` whose `uri` is a skill root (`skill://n`) or a directory below it
holding at least one file, with one page without `nextCursor` listing its direct children sorted by
URI: each file as a resource with its URI, its last path segment as `name` and its media type as
`mimeType`, and each child directory with its URI without a trailing slash, its last segment as
`name` and `mimeType` `inode/directory`; any other `uri`, or a `cursor`, is answered with `-32602`.

**Rationale:** D-23 chose directory reads on both sides; the result form is that of
[R-3](#references) (Directory listing: "direct children only", "Directory URIs have no trailing
slash", child directories `inode/directory`); single pages per TDS-001 D-21.

**Acceptance:**

1. Given a skill `n` with `SKILL.md`, `templates/a.md` and `templates/eu/b.md`, when
    `resources/directory/read` has `uri` `skill://n/templates`, then the result lists
    `skill://n/templates/a.md` and `skill://n/templates/eu` (`inode/directory`) and nothing else.
1. When `uri` is `skill://n/templates/a.md`, `skill://n/missing` or `skill://n/` then the answer is
    `-32602`.
1. Given the same server, then `capabilities.extensions` holds
    `{"io.modelcontextprotocol/skills": {"directoryRead": true}}`.

**Source:** D-23; [R-3](#references), Directory listing; [R-2](#references), Directories; TDS-001
FR-18.

**Depends on:** FR-8, FR-17

### FR-13 — Size limits of served skills

**Statement:** While preparing entries (FR-17), a server MUST log one warning per skill whose entry
has more than 512 files or more than 16,777,216 bytes as the sum of `size`, naming the skill and the
limit, and serve that skill unchanged.

**Rationale:** D-17 chose to warn on the server; servers SHOULD NOT serve such skills and "a skill
that does is not guaranteed to be loadable by any conforming host" ([R-3](#references), Limits).

**Acceptance:**

1. Given a skill of 513 files, when the server is entered, then one warning names the skill and 512
    files, and `skills/get` of it answers its entry.

**Source:** D-17; [R-3](#references), Limits.

**Depends on:** FR-17

### FR-14 — Dynamic skills not served

**Statement:** A server MUST NOT send an entry with `"resources": "dynamic"`.

**Rationale:** Every served skill has a fixed listing of files whose bytes its loader returns, so a
digest can always be published (derived).

**Acceptance:**

1. Given any served skill, then its entry's `resources` is an array.

**Source:** derived from FR-6 and FR-37: the listing of a `Skill` is fixed at construction.

### FR-15 — Skill configuration errors

**Statement:** The `MCPServer` constructor MUST raise `ValueError` when two skills share a name,
when a skill's description holds a C0, DEL or C1 character that `str.isspace()` does not treat as
whitespace (the description rule of FR-52, D-72 (b)), when a skill file URI equals an exact URI of
the server (the URI of a `Resource` or of a resource template without arguments given in
`resources`), when a skill file URI holds a character no skill URI holds (FR-52), or when a skill's
`resources` is `"dynamic"`.

**Rationale:** Two skills with one name would share URIs (FR-3); `Resource`s and argument-less
templates are both read by exact URI before a skill file would be (TDS-001 FR-53; the server keeps
them in one table of exact URIs, `src/draive/mcp/server.py:709-710` at a682ef1), so a collision with
either would make one of them unreachable (D-60). A dynamic skill has no file list to publish a
digest of and is never sent (FR-14); like the other cases, a configuration the server cannot serve
fails construction instead of being dropped (D-59). A skill file whose URI breaks FR-52's URI rule
would make every draive client refuse the whole entry, so the server refuses it too (D-73); so does
a description holding a control character other than whitespace (D-78), checked by the one owner of
the rule that the client's entry check also uses, `is_skill_description`
(`src/draive/mcp/skills/types.py:245-255` at 7351572).

**Acceptance:**

1. Given two skills named `a`, then construction raises `ValueError`.
1. Given a `Resource` with URI `skill://a/SKILL.md` and a skill `a`, then construction raises
    `ValueError`.
1. Given a resource template without arguments at `skill://a/SKILL.md` and a skill `a`, then
    construction raises `ValueError`; given a template with arguments whose pattern matches
    `skill://a/SKILL.md`, then construction succeeds and `resources/read` of that URI returns the
    skill file.
1. Given a dynamic skill (one `MCPSkillsClient` built from a `"resources": "dynamic"` entry), then
    construction raises `ValueError` and nothing is read through its loader.
1. Given a skill `a` with one file at the path `my file.md`, `a` U+00A0 `b.md`, `x` U+202E `.md` or
    `a` U+000A `b.md`, then construction raises `ValueError` naming skill `a`
    (`test_skill_file_with_a_character_no_skill_uri_holds_is_refused`).
1. Given a skill `a` built with `Skill.of` whose description is `x` U+001B `[2J`, `a` U+0000 `b`,
    `a` U+007F `b`, `a` U+009B `b` or `a` U+001B, then construction raises `ValueError` naming
    skill `a` and a control character in its description
    (`test_skill_with_a_control_character_in_its_description_is_refused`).
1. Given a skill `a` whose description is `The` U+0009 `a` U+000D U+000A `skill.` U+0085, or `a`
    U+001C `b` U+000B `c` U+000A, then construction and entering succeed and the served entry's
    `description` equals the given description
    (`test_skill_with_whitespace_controls_in_its_description_is_served`).

**Source:** derived from FR-3 and TDS-001 FR-53; D-59; D-60; D-73; D-78;
`src/draive/mcp/skills/server.py:53-75`, `269-278` and `src/draive/mcp/server.py:219-222`, `709-710`
at a682ef1; `src/draive/mcp/skills/server.py:85-89` at fae116f;
`src/draive/mcp/skills/server.py:75-76`, `src/draive/mcp/skills/types.py:245-255` and
`tests/test_mcp_skills_server.py:799-823` at 7351572.

### FR-16 — Failures while serving skills

**Statement:** When a skill's loader raises while a server reads a file for `resources/read`, the
server MUST answer with `-32603` and message `Internal error` and log the failure by exception type
with the skill name.

**Rationale:** Internal failures are `-32603` ([R-2](#references)); messages are not sent and
payloads are not logged (TDS-001 FR-72, FR-147). Failures while preparing entries fail the entering
of the server instead (FR-17).

**Acceptance:**

1. Given a skill whose loader raises `RuntimeError("secret")` for `a.md` after the server was
    entered, when a client reads `skill://n/a.md`, then the answer is `-32603` `Internal error`,
    and no log record contains `secret`.

**Source:** [R-2](#references), errors table; TDS-001 FR-72, FR-147.

### FR-17 — Entry preparation

**Statement:** Entering an `MCPServer` as a haiway `Disposable` MUST, in the entering task and
within a haiway scope `draive.mcp.skills` of its own (nested in the current scope when there is
one), read every file of every skill through its loader, compute its entry (FR-6, FR-7, FR-10), its
directory tree (FR-12) and its size check (FR-13), hold them in the serving state the entering
returns, and raise the loader's exception or `ValueError` (for frontmatter failing FR-10 or FR-49's
name and description check), returning no serving state, when any skill fails.

**Rationale:** D-12 chose preparation when the server starts serving, with an invalid skill failing
it; D-37 makes that the entering of the server, whose serving state carries the entries (TDS-001
FR-131). Entries then never change while a serving state lives, so `skills/list` and `skills/get`
cannot fail on a file. A file changed on disk after entering is served with its new bytes while the
entry keeps the old digest, and clients fail verification (D-12, option consequence). In a
`ServerContext`, haiway disposes the disposables it already entered when one fails
(`.venv/lib/python3.15/site-packages/haiway/context/disposables.py:107-171`). A host can enter its
disposables outside any haiway scope (`asgi()` under a `ServerContext` lifespan), while a loader may
need one, so the preparation opens its own (D-62; `src/draive/mcp/skills/server.py:78-99` at
a682ef1). Preparing in the entering task lets the caller's timeout and cancellation interrupt a
loader (D-61).

**Acceptance:**

1. Given a loader counting reads and a skill of three files, when the server is entered and
    `skills/list` is answered twice, then the loader was called three times.
1. Given a skill whose loader raises `FileException` for one file, then entering the server raises
    it.
1. Given the bridge serving such a skill, then the run raises `ClaudeCodeUnavailable` (TDS-001
    FR-129).
1. Given a skill whose loader reads its files through haiway `Files`, which needs a haiway scope
    (`src/draive/mcp/skills/server.py:91-92` at a682ef1), and a host entering the server outside
    any haiway scope, then entering succeeds and returns a serving state holding the skill's entry.
1. Given a loader awaiting for 5 s and the entering task cancelled after the loader started, then
    the loader receives the cancellation, the entering raises `asyncio.CancelledError` within 1 s,
    and no serving state exists.

**Source:** D-12; D-37; D-61; D-62; TDS-001 FR-131;
`.venv/lib/python3.15/site-packages/haiway/context/disposables.py:107-171`;
`src/draive/mcp/skills/server.py:78-99` at a682ef1.

**Depends on:** TDS-001 FR-131, TDS-001 FR-129

### FR-20 — Client declaration

**Statement:** The private extension declaration `MCPSkillsClient` carries MUST have identifier
`io.modelcontextprotocol/skills`, settings `{}`, `unsupported="core"` and no result types, so that
only a client built with `MCPSkillsClient` in `extensions` declares the extension, in
`server/discover` and in the later requests TDS-001 FR-150 leaves it in (TDS-001 FR-68, FR-173).

**Rationale:** The client opts in only when configured to (D-8), by passing the wrapper class
(D-43); `"core"` keeps entering working against servers without skills, and the client stops
declaring the extension after a `server/discover` that does not declare it (TDS-001 FR-150); the
client sends no settings because the extension defines none for clients ([R-3](#references)).

**Acceptance:**

1. Given `MCPClient.streamable_http(url=u, extensions=(MCPSkillsClient,))` and a server declaring
    the extension, then every request's `clientCapabilities.extensions` holds
    `{"io.modelcontextprotocol/skills": {}}`.
1. Given a client without it, then no request declares the extension.
1. Given a client with it and a server not declaring the extension, then entering succeeds and the
    requests after `server/discover` do not declare the extension.

**Source:** D-8; D-43; TDS-001 FR-68, FR-150, FR-173.

**Depends on:** TDS-001 FR-150, TDS-001 FR-173

### FR-21 — Use only after the server's declaration

**Statement:** `MCPSkillsClient.skills` and `skill` MUST read the client's `description` at the
start of every call and, when its `capabilities.extensions` does not hold
`io.modelcontextprotocol/skills` without a `revision` key, send no request of the extension, return
an empty sequence from `skills`, and raise `SkillUnavailable` with reason `"unsupported"` from
`skill`.

**Rationale:** "Clients issue `skills/list` and `skills/get` only after observing the server's
declaration" ([R-2](#references)); an unknown `revision` disables the extension (FR-22). Reading
`description` first makes a call on a client that is not entered raise its `MCPException` (TDS-001
Interfaces) before any cache is consulted, the part of FR-53 that D-39 leaves.

**Acceptance:**

1. Given a server not declaring the extension, when `skills()` is awaited, then it returns `()` and
    the server receives no `skills/list`.
1. When `skill("skill://a/SKILL.md")` is awaited, then `SkillUnavailable` with reason
    `"unsupported"` is raised and no request is sent.
1. Given a wrapper with a cached listing over a client that has exited, when `skills()` is awaited,
    then the `MCPException` of `MCPClient.description` is raised.

**Source:** [R-2](#references), Capabilities; TDS-001 Interfaces, `MCPClient.description`.

**Depends on:** FR-22

### FR-22 — Unknown `revision`

**Statement:** `MCPSkillsClient` MUST treat a server whose skills settings carry a `revision` key,
whatever its value, as not declaring the extension.

**Rationale:** "An absent `revision` means the initial revision, and a peer that receives a
`revision` it does not know should not enable the extension" ([R-1](#references)); the only revision
this implementation knows is the initial one ([R-4](#references) defines none).

**Acceptance:**

1. Given a server declaring `{"io.modelcontextprotocol/skills": {"revision": "2"}}`, then `skills()`
    returns `()` without a request.

**Source:** [R-1](#references), versioning.

### FR-23 — Listing remote skills

**Statement:** `MCPSkillsClient.skills` MUST send `skills/list`, follow `nextCursor` until it is
absent or repeats a cursor of the same listing, return one lazy `Skill` per valid entry (FR-52) in
the order received, and, when the pages of one listing together take longer than the wrapped
client's `request_timeout` seconds measured from the start of the listing, raise `MCPTimeout`
carrying the method `skills/list` and `request_timeout` as its timeout, caching nothing of that
listing (FR-24).

**Rationale:** Same pagination rule as TDS-001 FR-19, its overall deadline included (D-66): a cycle
check does not stop a server issuing a fresh cursor on every page, which otherwise keeps the
listing, and every skills tool waiting on it, running without end (OQ-23). The deadline bounds time,
not memory, as in the core (TDS-001 D-103). The core's private deadline helper (`_listing_deadline`,
`src/draive/mcp/client.py:1718-1738` at 2cb0a1a) moved into the private extension seam so that both
use one (D-66); since D-81 the seam's `paged` reads the pages of both listings and the core's
`tools/list` within that helper, now named `overall_deadline`
(`src/draive/mcp/extensions.py:384-406`, `465-495` at f9882999). Skills are built without reading
files (FR-25).

**Acceptance:**

1. Given a server returning two pages of one skill each, then `skills()` returns two skills and the
    server received two `skills/list` requests, the second with the first page's cursor.
1. Given a server returning `nextCursor` `"c"` twice, then listing stops after the second page.
1. Given a client with `request_timeout=0.2` and a server answering every `skills/list` at once with
    one skill and a `nextCursor` it never issued before, when `skills()` is awaited, then
    `MCPTimeout` with `method` `"skills/list"` and `timeout` `0.2` is raised 0.2 s (+ 0.05 s) after
    the call, and a second `skills()` sends `skills/list` again.
1. The acceptance criteria of TDS-001 FR-19 still pass after the deadline helper moved.

**Source:** [R-2](#references), Listing; TDS-001 FR-19, D-103; D-66.

**Depends on:** FR-21, FR-24, FR-52, TDS-001 FR-19

### FR-24 — Caching skills results

**Statement:** For as long as it lives, `MCPSkillsClient` MUST answer `skills` from a previous
complete listing, and `skill(uri)` from a previous `skills/get` result for that URI or the entry of
a previous complete listing, without a request exactly while fewer than `ttlMs` milliseconds have
passed since that result was received (for a listing, while every page's `ttlMs` milliseconds have
not passed since that page was received; a page with `ttlMs` `0` or absent never reused), and send
the request otherwise.

**Rationale:** The client caches by `ttlMs` (D-3, TDS-001 FR-17); `skills/list` entries are complete
so a `skills/get` is not needed for a listed skill ([R-2](#references)). The client connects once
(TDS-001 FR-172), so a wrapper's cache never crosses connections (D-39).

**Acceptance:**

1. Given `skills/list` with `ttlMs` `60000`, when `skills()` is awaited twice within one second,
    then the server receives one `skills/list`.
1. Given that listing, when `skill(uri)` of a listed URI is awaited, then no `skills/get` is sent.
1. Given `ttlMs` `0`, then every call sends its request.
1. Given a listing whose first page has `ttlMs` `2000` and whose second page, with `ttlMs` `60000`,
    arrives 1 s after the first, when `skills()` is awaited again 2.5 s after the first page was
    received, then the server receives a second `skills/list`
    (`test_listing_lifetime_counts_each_page_from_its_receipt`).

**Source:** D-3; D-39; D-81; TDS-001 FR-17, FR-172; [R-2](#references), Listing;
`tests/test_mcp_skills_client.py:548-566` at f9882999.

**Depends on:** TDS-001 FR-172

### FR-25 — No retrieval ahead of need

**Statement:** `MCPSkillsClient` MUST send `resources/read` or `resources/directory/read` for a
skill only from within that skill's `instructions()` (for `SKILL.md`), `resource(path)` (for that
path) or a `read_skill_resource` call (FR-31, FR-47, FR-69), never while listing, getting,
searching, building skills or tools, or loading the skills tools.

**Rationale:** "Hosts MUST NOT retrieve a skill's files ahead of need, whether on connection, on
listing, or at approval" ([R-3](#references)).

**Acceptance:**

1. Given a server with three skills, when `skills()`, `skill(uri)`,
    `MCPSkillsClient.tools(c).load()` and `search_skills` are awaited, then the server receives no
    `resources/read` and no `resources/directory/read`.

**Source:** [R-3](#references), Integrity and verification.

### FR-26 — Digest and size verification

**Statement:** Before returning content of a file listed in the held entry, a remote skill MUST
compare the length and SHA-256 of its bytes (the UTF-8 encoding of a `text` content, the decoded
bytes of a `blob` content) with the entry's `size` and then its `digest`, and raise
`SkillVerificationFailed` without returning or caching the content: with reason `"size"` when the
length differs, without computing the digest, and with reason `"digest"` when only the digest
differs.

**Rationale:** "When a host retrieves a file listed in a skill's resources, it MUST verify the
content against that entry's digest and size"; "hosts MUST NOT use the unverified content"
([R-3](#references), [R-5](#references)); UTF-8 for text per D-13 and the conformance client
([R-11](#references)).

**Acceptance:**

1. Given an entry for `a.md` with `size` `5` and the digest of `hello`, when the server returns the
    text `hellp`, then `resource("a.md")` raises `SkillVerificationFailed` with reason `"digest"`.
1. When the server returns `hello!` (length and digest both differ), then the reason is `"size"`.
1. When the server returns a blob of base64 `aGVsbG8=`, then `hello` is returned.

**Source:** [R-3](#references), Integrity and verification; [R-5](#references); D-13.

**Depends on:** FR-46

### FR-27 — Frontmatter verification

**Statement:** The loader of a remote skill MUST, when it loads `SKILL.md` and after the checks of
FR-26, normalize its frontmatter per [Frontmatter values](#frontmatter-values), compare it for
equality as defined there with the held entry's `frontmatter`, and raise `SkillVerificationFailed`
with reason `"frontmatter"` when they differ or the frontmatter has no JSON value there (a YAML
anchor or alias, a size above 65,536 bytes, no closing line within 131,079 characters and a nesting
deeper than 8 nodes included).

**Rationale:** "Any discrepancy MUST be treated as a verification failure equivalent to a digest
mismatch, and the skill MUST NOT be loaded" ([R-3](#references)). D-29 puts the check in the loader,
so `resource("SKILL.md")` and `instructions()` both apply it; D-30 defines equality. D-65 refuses
anchors and aliases before any expansion: a remote `SKILL.md` of a few hundred bytes with nested
aliases otherwise stalls the event loop for seconds and takes gigabytes of memory (OQ-22). D-70
refuses frontmatter above 65,536 bytes before parsing it: without aliases YAML still parses at about
2.2 s per MB on the event loop, bounded only by the 16 MiB message limit. D-77 refuses frontmatter
nested deeper than 8 nodes while parsing it, since within the byte cap deeply nested flow lists
still took PyYAML 3.25 s, and bounds the search for the closing line by the cap, since splitting a
16 MiB file of tiny lines took 515 MB of memory ([Unverified](#unverified)). As a verification
failure, it drops the cached entry (FR-45).

**Acceptance:**

1. Given an entry with `description` `"A"` and a `SKILL.md` whose frontmatter says `"B"`, when
    `instructions()` is awaited, then `SkillVerificationFailed` with reason `"frontmatter"` is
    raised.
1. Given an extra key in the file absent from the entry, then the same exception is raised, also
    from `resource("SKILL.md")`.
1. Given a `SKILL.md` with `date: 2026-01-01` and an entry with `"date": "2026-01-01"`, then
    `instructions()` returns the body.
1. Given a listed skill whose `SKILL.md` frontmatter is that of FR-10's anchored lists `&a0` to
    `&a8` (9^9 strings once expanded, under 1,000 bytes), when `instructions()` is awaited, then
    `SkillVerificationFailed` with reason `"frontmatter"` is raised within 1 s, and the next
    `skill(uri)` of that URI sends `skills/get` (FR-45).
1. Given a `SKILL.md` whose frontmatter holds an anchor that no alias uses, `x-team: &t core`, and
    an entry with `"x-team": "core"`, when `resource("SKILL.md")` is awaited, then
    `SkillVerificationFailed` with reason `"frontmatter"` is raised.
1. Given `read_skill` of a skill whose `SKILL.md` frontmatter holds an alias, then the model
    receives a tool error naming the URI and `verification failed` (FR-36).
1. Given a listed skill whose entry matches a `SKILL.md` frontmatter of 65,537 bytes, padded either
    with ASCII or with `é` (under the limit in characters, over it in bytes), and a listing `ttlMs`
    of 60,000, when `instructions()` is awaited, then `SkillVerificationFailed` with reason
    `"frontmatter"` is raised, the YAML parser is never called, and the next `skills()` sends
    `skills/list` (FR-45)
    (`test_frontmatter_over_the_limit_fails_verification_unparsed_and_refreshes`).
1. Given the same skill with a frontmatter of exactly 65,536 bytes, when `instructions()` is
    awaited, then it returns the body (`test_frontmatter_at_the_limit_is_verified`).
1. Given a listed skill whose entry matches a `SKILL.md` frontmatter, within 65,536 bytes, holding
    48 flow lists each nested 300 deep, and a listing `ttlMs` of 60,000, when `instructions()` is
    awaited, then `SkillVerificationFailed` with reason `"frontmatter"` is raised within 1 s and
    the next `skills()` sends `skills/list` (FR-45)
    (`test_frontmatter_nested_deeply_within_the_limit_fails_verification_at_once`).
1. Given a `SKILL.md` of a valid frontmatter followed by 8,388,608 lines of `a` and `\n` (16 MiB),
    when `ParsedSkillFile.with_values` parses it, then its peak memory stays below four times the
    file's size and the body is returned with its line breaks as `\n` and the last one dropped
    (`test_skill_file_of_tiny_lines_is_parsed_in_bounded_memory`).

**Source:** [R-3](#references), Integrity and verification; D-29; D-30; D-65; D-70; D-77;
`src/draive/skills/types.py:889-893` and `src/draive/mcp/skills/client.py:778-791` at fae116f;
`src/draive/skills/types.py:866-906`, `911-949`, `956-992`,
`src/draive/mcp/skills/client.py:685-705`, `813-832`, `tests/test_mcp_skills_client.py:1063-1087`
and `tests/test_skills_lazy.py:470-482` at 7351572.

**Depends on:** FR-26, FR-45

### FR-28 — Dynamic remote skills

**Statement:** `MCPSkillsClient` MUST build a skill from an entry with `"resources": "dynamic"`
whose `resources` is `"dynamic"`, whose loader verifies the frontmatter of `SKILL.md` per FR-27, and
whose `resource(path)` reads any valid relative path under the skill root without digest or size
checks and without counting the bytes it returns.

**Rationale:** D-19 chose to load dynamic skills with the frontmatter checked; the 16 MiB limit on
the bytes actually read belongs to the activation that owns the read window (D-45, FR-67) and to
each tool of `Skill.resources_tool()` (FR-68, D-49), so the `Skill` stays immutable.

**Acceptance:**

1. Given a dynamic entry `skill://d/SKILL.md`, when `resource("x/y.md")` is awaited, then the server
    receives `resources/read` of `skill://d/x/y.md` and its content is returned unverified.
1. Given a dynamic skill and reads through `resource` totalling 16,777,217 bytes, then every read
    returns its content.
1. Given a frontmatter mismatch, then `instructions()` raises per FR-27.

**Source:** D-19; D-45; D-49; [R-3](#references), Skill entries.

**Depends on:** FR-27

### FR-29 — Size limits of remote skills

**Statement:** `MCPSkillsClient` MUST accept entries with any number of files and any total `size`.

**Rationale:** D-17 chose to load on the client; hosts "MUST support skills up to and including
these limits, and MAY support larger ones" ([R-3](#references)). Dynamic skills keep the read limits
of FR-67 and FR-68 (D-19, D-49).

**Acceptance:**

1. Given an entry with 600 files totalling 20 MiB, then `skills()` returns it.

**Source:** D-17; D-49; [R-3](#references), Limits.

### FR-30 — Skill identity and name collisions

**Statement:** The skills tools MUST identify every remote skill by its client identifier and
`SKILL.md` URI, and show a skill's name in the catalog and search results as
`<client identifier>_<name>` exactly when another listed skill of another client has the same name.

**Rationale:** "Hosts **MUST** preserve both server identity and URI in registries, approvals, and
caches" ([R-2](#references)); D-24 chose a prefix on collision, as TDS-001 D-13 does for tools.
Skills with one name on one server keep one display name; every line also shows server and URI
(FR-35), which still tells them apart ([R-5](#references): "hosts MUST disambiguate them").

**Acceptance:**

1. Given servers `s1` and `s2` both serving a skill named `refunds`, then the catalog shows
    `s1_refunds` and `s2_refunds`; a skill named `other` only on `s1` is shown as `other`.
1. When `read_skill` is called with `server` `s2` and the URI, then the request goes to `s2`.

**Source:** [R-2](#references), Identity; D-24; TDS-001 D-13.

### FR-31 — Directory reads on the client

**Statement:** `read_skill_resource` of a URI that is the root of an activated skill with a file
list, or a directory above a file of its held entry, MUST answer, on a server declaring
`directoryRead: true`, with the children FR-70 keeps of the server's `resources/directory/read`
result as a list of child URIs and media types filtered to the URIs of files of the held entry and
of directories above them, and, on a server not declaring it, with a response saying that directory
listing is not available, for any activated skill sending no `resources/directory/read` to such a
server.

**Rationale:** D-23 chose directory reads on both sides; "clients MUST NOT call
`resources/directory/read` against a server that has not declared `directoryRead: true`" and hosts
"MUST NOT treat a live directory result as extending the retained manifest" ([R-3](#references),
[R-2](#references)). The URIs of a dynamic skill, which has no file list to tell directories from
files, are routed by FR-69 (D-54).

**Acceptance:**

1. Given an activated skill listing `skill://a/t/x.md` and a server whose directory read of
    `skill://a/t` returns `x.md` and `y.md`, when `read_skill_resource(server, "skill://a/t")` is
    called, then the response lists `skill://a/t/x.md` only.
1. Given a server declaring no `directoryRead`, then the response says that directory listing is not
    available and no request is sent.

**Source:** D-23; [R-3](#references), Capabilities, Directory listing; [R-2](#references). D-54.
D-72.

**Depends on:** FR-44, FR-47, FR-70

### FR-32 — No execution and no tool grants

**Statement:** draive MUST NOT execute, import or write to disk the content of a skill file, or
derive tool availability or permissions from a skill's `allowed-tools`.

**Rationale:** "Hosts **MUST NOT** allow MCP-served skill content to cause host-side code execution
without explicit per-skill user approval" ([R-5](#references), per WebExplorer); `allowed-tools`
"MUST be ignored for MCP-origin skills unless the user has explicitly approved that grant for that
skill" ([R-3](#references), Security). draive has no approval flow, so it executes nothing and
grants nothing.

**Acceptance:**

1. A code search of `src/draive/skills` and `src/draive/mcp/skills` finds no `exec`, `eval`,
    `subprocess`, `importlib` or file write applied to skill content.
1. Given a remote skill with `allowed-tools: Bash`, then the skills tools offer the same tools as
    without it.

**Source:** [R-5](#references), Security.

### FR-33 — Untrusted skill content

**Statement:** The skills tools MUST NOT change the model instructions: remote skill content reaches
the model through them only as `read_skill` and `read_skill_resource` responses, and remote
frontmatter only in the `read_skill` description.

**Rationale:** Skill content is untrusted ([R-5](#references), Security); the catalog lives in a
tool with no instruction changes (D-10). `Agent.from_skill` of a remote skill uses its body as
instructions (FR-38) by the developer's explicit choice; see [Trust boundaries](#trust-boundaries).

**Acceptance:**

1. Given an agent using only `MCPSkillsClient.tools(c)`, when a skill is activated, then the agent's
    instructions are unchanged and the body appears only in a tool response.

**Source:** D-10; [R-5](#references), Security.

### FR-34 — Failures of remote skills

**Statement:** A remote skill MUST raise `SkillLoadingFailed` (with the `MCPException` as
`__cause__`) when the `resources/read` of a file fails with an `MCPException` other than
`MCPProtocolError` `-32602`, and `SkillResourceMissing` when it fails with `-32602`.

**Rationale:** Translate transport errors into typed domain exceptions (D-5); `-32602` means the
file is unknown ([R-2](#references)).

**Acceptance:**

1. Given a server that times out on `resources/read`, when `resource("a.md")` is awaited, then
    `SkillLoadingFailed` is raised and its `__cause__` is `MCPTimeout`.
1. Given a server answering `-32602`, then `SkillResourceMissing` is raised.

**Source:** D-5; [R-2](#references), errors table; TDS-001 Exceptions.

### FR-35 — Catalog tool

**Statement:** `MCPSkillsClient.tools(*clients, skills_limit=100)` MUST return a `ToolsProvider`
whose `load()` returns a tool `read_skill` with required string arguments `server` and `uri`, whose
description lists, for the first `skills_limit` skills of the clients' listings in client order and
then listing order, one line with the display name (FR-30), description, server and URI, and, when
more skills exist, a line stating how many more exist and that `search_skills` finds them; a call
returns the text
`Skill <name> from server <server>, base URI <root>; resolve relative references against the base URI.`
followed by a blank line and the body of `SKILL.md` as `instructions()` returns it (FR-49), taken
from the one parse that verified the file (FR-27), so that a call parses the frontmatter once;
`tools` raises `ValueError`, building nothing, when given no client, two clients with the same
identifier, or a `skills_limit` below 1.

**Rationale:** D-10 chose the catalog in a tool keyed by server and URI; D-21 chose a skills limit
with a search tool beyond it, default 100 (the default the user saw in OQ-16); the model needs the
server and base URI to resolve relative references ([R-3](#references), Hosts: End-to-End
Integration). D-77 (b) has `read_skill` reuse the parse that verified `SKILL.md`.

**Acceptance:**

1. Given one client `docs` with skill `a` (`description` `"Alpha"`), when the provider is loaded,
    then `read_skill`'s description contains `a`, `Alpha`, `docs` and `skill://a/SKILL.md`, and no
    `search_skills` tool is returned.
1. When `read_skill(server="docs", uri="skill://a/SKILL.md")` is called, then the response starts
    with `Skill a from server docs, base URI skill://a;` and contains the body.
1. Given 101 skills and the default limit, then the description lists 100 of them and says that 1
    more exists and that `search_skills` finds it.
1. `tools(c, skills_limit=0)`, `tools()` and `tools(c, c)` each raise `ValueError`.
1. Given a listed skill `a` with a file list, or a dynamic one, when `read_skill` of it is called
    once, then the YAML parser runs once and the response ends with the body of `a`
    (`test_read_skill_parses_the_frontmatter_once`).

**Source:** D-10; D-21; D-77; `src/draive/mcp/skills/client.py:673-705`, `1099-1126` and
`tests/test_mcp_skills_tools.py:206-225` at 7351572; [R-3](#references), Hosts: End-to-End
Integration; the `ValueError` cases are derived from FR-30 (a server argument names one client, so
identifiers are unique) and from D-21's wording "load up to defined skills limit, above the limit
[...] provide tool search tool" (search is added above the limit, not in place of the catalog, so
the catalog lists at least one skill).

**Depends on:** FR-23, FR-27, FR-30, FR-43, FR-56

### FR-36 — Model-visible skill failures

**Statement:** The skills tools and the resources tool MUST raise `ToolError` with a message naming
the server and URI (or the path) and the failure class (unavailable, missing, verification failure,
loading failure, invalid path) for every `SkillException`, every `MCPException` and every invalid
argument, without file content, with a `server` that names no client (D-80) and a `uri` the model
gave (D-83) escaped and cut as the client's log lines are.

**Rationale:** Deliberate tool failures are visible to the model (D-3); today such failures reach
the model as the exception type only (`src/draive/tools/toolbox.py:704-714`). The toolbox logs a
`ToolError` message verbatim (`src/draive/tools/toolbox.py:729-733` at 28274e28), so a line break in
a server name or URI the model gave could forge log lines (D-80, D-83).

**Acceptance:**

1. Given `read_skill_resource` of a file failing verification, then the model receives a tool
    response containing the URI and `verification failed`.
1. Given `read_skill(server="nope", uri=u)`, then the response names the unknown server.
1. Given one client `a` and a `server` of `z`, a line feed and `forged`, when `read_skill` or
    `read_skill_resource` is called, then it raises `ToolError` with the text
    `Unknown MCP server: z\nforged`, a backslash and `n` in place of the line feed, and sends
    nothing (D-80).
1. Given one client `docs` and a `uri` of `skill://missing/x`, a line feed and `forged/SKILL.md`,
    when `read_skill` or `read_skill_resource` is called, then it raises `ToolError` whose text
    holds no line feed and holds `skill://missing/x\nforged/SKILL.md`, a backslash and `n` in place
    of the line feed (D-83).

**Source:** D-3; D-80; D-83; `src/draive/tools/toolbox.py:704-714`, `743-749`;
`tests/test_mcp_skills_tools.py:355-372` at f9882999; `src/draive/tools/toolbox.py:729-733` and
`tests/test_mcp_skills_tools.py:387-396` at 28274e28.

### FR-37 — Lazy skill model

**Statement:** A `Skill` MUST hold for each file only its normalized relative path and metadata (or
`"dynamic"` for a remote dynamic skill, FR-28), hold a `SKILL.md` key in a file list (construction
otherwise raises `ValueError`), and obtain the content of `resource(path)` by calling its loader
with the normalized path at the time of the call.

**Rationale:** D-9 chose one lazy `Skill` whose files are read through an async `resource(path)`
backed by a loader; `instructions()` needs `SKILL.md` (FR-49).

**Acceptance:**

1. Given a skill whose loader counts calls, when `resource("./a.md")` is awaited twice, then the
    loader was called twice with `a.md`.
1. Given `resources` without `SKILL.md`, then constructing the `Skill` raises `ValueError`.
1. Given a local or in-memory skill without `missing.md`, when `resource("missing.md")` is awaited,
    then `SkillResourceMissing` is raised and the loader is not called; a remote skill with a file
    list raises per FR-44 (D-28).

**Source:** D-9; `src/draive/skills/types.py:310-340` (path rules kept).

### FR-38 — `Agent.from_skill` with lazy instructions

**Statement:** `Agent.from_skill` MUST await `skill.instructions()` at the start of every turn and
use its result as that turn's instructions, reading no skill file at construction, through a private
step that leaves the signature of `Agent.generative` unchanged.

**Rationale:** Instructions are loaded on need (D-9; [R-3](#references)); reading per turn keeps the
loader the one owner of the content; D-16 chose a private step.

**Acceptance:**

1. Given a skill whose loader counts calls, when `Agent.from_skill(skill)` is built, then the loader
    was not called; after two turns it was called twice for `SKILL.md`.
1. Given a loader raising `SkillVerificationFailed`, then the turn fails with that exception.
1. The signature of `Agent.generative` is the one at `src/draive/agents/agent.py:126-166`.

**Source:** D-9; D-16; `src/draive/agents/agent.py:222-231`, `357-439`.

### FR-39 — Observability

**Statement:** The skills components MUST log through `ctx.log_*` at warning level each skipped
invalid entry (FR-52), each skipped directory child (FR-70), each verification failure and each
client skipped by FR-65, with the client identifier or server name, the skill URI (none for a
skipped client; the child's and the directory's URI for a skipped child) and the reason or exception
type, and with no file content, frontmatter value other than the name, or header value in any
record.

**Rationale:** Failures are reported through `ctx` observability before typed exceptions are raised
(`AGENTS.md`, Logging & Observability); payloads stay out of logs (TDS-001 FR-72). Requests are
already counted by TDS-001 FR-73.

**Acceptance:**

1. Given a digest mismatch, then one warning record names the server, the URI and `digest`, and no
    record contains the file's bytes.

**Source:** `AGENTS.md`, Logging & Observability; TDS-001 FR-72, FR-73.

### FR-40 — Tests

**Statement:** The change MUST add offline unit tests that check every acceptance criterion of the
requirements FR-1 to FR-70 that are not withdrawn and of NFR-1 to NFR-3, except those of FR-40,
FR-41 and FR-61 and FR-32's code-search criterion, which are checked by review, the documentation
build and the live check, against in-process servers and clients, and migrate the tests of
[Compatibility and migration](#compatibility-and-migration) to the lazy `Skill`; FR-61 is the live
check.

**Rationale:** No network in unit tests; behavior changes get tests (`AGENTS.md`, Testing & CI).

**Acceptance:**

1. `make test` passes with no test opening a network connection outside loopback.
1. Every acceptance criterion of the requirements FR-1 to FR-70 that are not withdrawn and of NFR-1
    to NFR-3, except those named in the statement, maps to at least one test.

**Source:** `AGENTS.md`, Testing & CI; TDS-001 NFR-4.

### FR-41 — Documentation

**Statement:** The change MUST update the documentation so that `docs/guides/Skills.md`,
`skills/draive/references/generation.md` (lines 238-262), `skills/draive/references/workflows.md`
(lines 104, 115, 149), `docs/guides/Agents.md` (`Agent.from_skill`) and `llms.txt` describe the lazy
`Skill`, `Skill.of` and the per-turn instructions of `Agent.from_skill`, a new section of
`docs/guides/Skills.md` describes serving skills with `MCPServer(skills=...)` and consuming them
with `MCPSkillsClient` and its tools (stating that the extension is Beta and opt-in on both sides,
and that a provider of `MCPSkillsClient.tools(...)` is meant for one agent or conversation, since
callers sharing one provider share its activations and the read counts of dynamic skills),
`docs/guides/ClaudeCode.md` describes `ClaudeCodeConfig.skills` and states that it has no effect for
now, since Claude Code 2.1.348, the version of the last live check of FR-61, never asks the bridge
for skills, and `docs/guides/Skills.md` states that unknown frontmatter keys are ignored and that
each tool of `Skill.resources_tool()` caps its reads of a dynamic skill at 16 MiB for the tool's
lifetime, so the resource reads of a long-lived `Agent.from_skill` agent fail permanently once 16
MiB is reached, while a direct `Skill.resource` call is not capped (FR-68).

**Rationale:** Docs follow API changes (`AGENTS.md`, Documentation); C-3. D-64 ships
`ClaudeCodeConfig.skills` while Claude Code ignores it, so the guide says so; D-68 keeps one
provider per agent or conversation by documentation, since a provider receives no identity of a
conversation (`src/draive/tools/types.py:179-186` at a682ef1).

**Acceptance:**

1. `rg -n "Unknown top-level frontmatter fields raise an error" docs` finds nothing.
1. `rg -n "MCPSkillsClient" docs/guides/Skills.md` finds the new section, which contains `Beta`.
1. The new section of `docs/guides/Skills.md` states that a provider of `MCPSkillsClient.tools(...)`
    is meant for one agent or conversation and that sharing it shares activations and read counts.
1. `docs/guides/ClaudeCode.md` describes `ClaudeCodeConfig.skills`, states that it has no effect on
    Claude Code 2.1.348 and names that version.
1. `docs/guides/Skills.md` states the 16 MiB cap of the resources tool over a dynamic skill, that it
    lasts for the tool's lifetime so that a long-lived `Agent.from_skill` agent's resource reads
    fail permanently once 16 MiB is reached, and that `Skill.resource` is not capped.
1. `make docs` succeeds.

**Source:** `AGENTS.md`, Documentation; `docs/guides/Skills.md:55`; C-3; D-49; D-64; D-68.

### FR-42 — Public exports

**Statement:** The change MUST export `Skill`, `SkillResource`, `SkillLoading`, `SkillException`,
`SkillLoadingFailed`, `SkillResourceMissing`, `SkillVerificationFailed` and `SkillUnavailable` from
`draive`, and `MCPSkillsClient` as the only name of this extension exported from `draive.mcp`.

**Rationale:** Public surface is centralized (`AGENTS.md`, Contribution Checklist); the public
surface of the extension is `MCPServer(skills=...)` and `MCPSkillsClient`, and its wire types and
identifier constant stay private to `draive.mcp` (D-38; TDS-001 D-72).

**Acceptance:**

1. `from draive import SkillVerificationFailed, SkillUnavailable, SkillLoading` and
    `from draive.mcp import MCPSkillsClient` succeed.
1. `draive.mcp.__all__` holds none of the wire types of [Wire types](#wire-types) and no constant of
    the extension identifier.

**Source:** `AGENTS.md`; D-38; TDS-001 D-72; `src/draive/__init__.py:305-311`, `575-579`.

### FR-43 — Loading a skill by URI

**Statement:** `MCPSkillsClient.skill(uri)` and `read_skill` MUST obtain a skill not in the current
listing with `skills/get`, and raise `SkillUnavailable` with reason `"not_served"` when the server
answers `-32602`.

**Rationale:** "Hosts **MUST** support loading by URI, including skills that do not appear in a
listing" ([R-2](#references)).

**Acceptance:**

1. Given a server whose `skills/list` is empty and that serves `skill://hidden/SKILL.md`, when
    `skill("skill://hidden/SKILL.md")` is awaited, then the server receives `skills/get` and a
    `Skill` named `hidden` is returned.
1. Given a URI the server does not serve, then `SkillUnavailable` with reason `"not_served"` is
    raised.

**Source:** [R-2](#references), Getting.

**Depends on:** FR-24

### FR-44 — Reads restricted to the manifest

**Statement:** A remote skill with a file list MUST map each file entry of its held entry to the
relative path of its URI under the skill root and answer a read of a URI under its root that is
neither a file of the held entry nor a directory routed per FR-31, through `Skill.resource` or
`read_skill_resource`, with `SkillVerificationFailed` reason `"unlisted"` without sending a request.

**Rationale:** "hosts MUST resolve reads of the skill's files only to URIs listed in that entry's
`resources`, and MUST treat a read of an unlisted file within the skill as a verification failure"
([R-3](#references)).

**Acceptance:**

1. Given an activated skill `skill://a/SKILL.md` listing `skill://a/b.md`, when
    `read_skill_resource(server, "skill://a/c.md")` is called, then the response reports a
    verification failure and the server receives no `resources/read`.
1. When `resource("c.md")` of that skill is awaited, then `SkillVerificationFailed` with reason
    `"unlisted"` is raised and no request is sent.

**Source:** [R-3](#references), Integrity and verification; [R-2](#references), Integrity; D-28.

**Depends on:** FR-46, FR-52

### FR-45 — Refresh after a verification failure

**Statement:** On a verification failure of a remote skill, `MCPSkillsClient` MUST drop its cached
listing and its cached entry and files for that skill's URI, so that the next `skills()` sends
`skills/list` and the next `skill(uri)` or `read_skill` of it sends `skills/get`, without retrying
the failed read.

**Rationale:** D-20 chose refresh without retry; the host "rejects content and refreshes the entry"
([R-2](#references)); a skill already activated keeps its held entry (FR-46, FR-62) and fails again
until it is activated anew; D-31 also drops the listing so FR-24 cannot hand back the stale entry.

**Acceptance:**

1. Given a listing cached for 60 s and a digest mismatch on `a.md`, when `read_skill` is called
    again for that skill, then the server receives `skills/get` of it.
1. Given the same mismatch, when `skills()` is awaited, then the server receives `skills/list`.
1. The failed read sends one `resources/read` and no second one.

**Source:** D-20; D-31; [R-2](#references), errors table.

**Depends on:** FR-24, FR-55

### FR-46 — Entry held by a remote skill

**Statement:** A remote `Skill` MUST verify every read against the entry it was built from, for its
whole lifetime.

**Rationale:** "For the whole of that window the host holds the entry from which it loaded the
skill"; hosts "MAY hold the window open longer, never shorter" ([R-3](#references)). A `Skill` is
immutable, so binding it to its entry holds the window as long as the skill is used; the tools hold
it per activation (FR-62).

**Acceptance:**

1. Given a remote skill, when the server's listing changes a file's digest and the cache expires,
    then `resource` of that file on the same `Skill` still verifies against the old entry.

**Source:** [R-3](#references), Integrity and verification.

### FR-47 — Read tool

**Statement:** The provider of FR-35 MUST also return a tool `read_skill_resource` with required
string arguments `server` and `uri` that reads a file of a skill activated in the provider's
registry (FR-62) for that server, returns UTF-8 text for a textual media type that decodes and
`ResourceContent` otherwise, and fails a URI outside every activated skill's root with a `ToolError`
telling the model to call `read_skill` first.

**Rationale:** The SEP's host sketch reads supporting files by server and URI ([R-3](#references));
the text rule is the resources tool's (`src/draive/skills/types.py:384-395`); a read is resolved
only against a held entry (FR-44).

**Acceptance:**

1. Given activated skill `a` with `references/g.md` (`text/markdown`), when
    `read_skill_resource(server, "skill://a/references/g.md")` is called, then the response is the
    file's text.
1. Given no activated skill, then the response tells the model to call `read_skill` first.

**Source:** [R-3](#references), Reading; `src/draive/skills/types.py:384-395`.

**Depends on:** FR-44, FR-62

### FR-48 — Local skill loading

**Statement:** `Skill.from_directory` MUST read `SKILL.md` and list the directory's regular files,
read no other file, and return a skill whose loader reads the file at the requested path below the
resolved root at each call through haiway `Files`.

**Rationale:** D-9: local skills also stop reading their files on load; `SKILL.md` is needed for
name and description and their checks (kept, `src/draive/skills/types.py:257-266`, `403-420`).

**Acceptance:**

1. Given a directory with `SKILL.md` and `big.bin`, when `from_directory` returns, then `big.bin`
    was not opened, and `has_resource("big.bin")` is `True`.
1. When `big.bin` is changed and `resource("big.bin")` is awaited, then the new bytes are returned.
1. The current tests of FR-40's migration list pass with `await skill.instructions()` in place of
    `skill.instructions`.

**Source:** D-9; `src/draive/skills/types.py:245-302`.

### FR-49 — Verified instructions of a skill

**Statement:** `Skill.instructions()` MUST load `SKILL.md` through `resource("SKILL.md")`, parse its
frontmatter with the current rules, and either raise `SkillVerificationFailed` with reason
`"frontmatter"` when its `name` or `description` differs from the skill's fields or return the body
after the frontmatter with every line break `str.splitlines` recognizes turned into `\n` and the
break ending its last line dropped (D-56).

**Rationale:** The `SKILL.md` file owns the body; the fields are copies made at listing, so a
difference means the file changed since (one owner, checked).

**Acceptance:**

1. Given a local skill whose `SKILL.md` description is edited after loading, when `instructions()`
    is awaited, then `SkillVerificationFailed` with reason `"frontmatter"` is raised.
1. Given an unchanged file, then the body is returned as `from_directory` returns it today.
1. Given a local skill whose `SKILL.md` body after the frontmatter is `a\r\nb\r\n`, when
    `instructions()` is awaited, then it returns `a\nb`.

**Source:** D-9; `src/draive/skills/types.py:455-508`; D-56; `src/draive/skills/types.py:806-853`
and `tests/test_skills_lazy.py:440-466` at e006f4a.

### FR-50 — In-memory skills

**Statement:** `Skill.of(name, *, description, instructions, files={}, meta=None)` MUST render
`SKILL.md` as a YAML frontmatter of `name` and `description`, serialized with quoting such that
parsing it per FR-49 yields exactly the given strings, followed by the instructions, raise
`ValueError` for a name or description failing the Agent Skills checks of
`src/draive/skills/types.py:400-420`, for a `SKILL.md` key in `files` or for an invalid path, and
return a skill whose loader returns the rendered `SKILL.md` (`text/markdown`) or the given file.

**Rationale:** D-15 chose to synthesize `SKILL.md`, so the file stays the one owner of the body
(FR-49) and every `Skill` holds one (FR-37).

**Acceptance:**

1. Given `Skill.of("a", description="A", instructions="Do it.")`, then `await instructions()` is
    `Do it.` and `await resource("SKILL.md")` starts with `---`.
1. Given `name="A_B"`, or `files={"SKILL.md": c}`, then `ValueError` is raised.
1. Given `description="*Use: when needed"` (a leading special character and `: `), then
    `await instructions()` succeeds and the frontmatter of `await resource("SKILL.md")` parses to
    that description.
1. Given `instructions="a\rb\r\n"` or `instructions="line\u2028separator\n"`, then
    `await instructions()` is `a\nb\n` or `line\nseparator\n` respectively (D-56).

**Source:** D-15; `src/draive/skills/types.py:180-217`, `400-420`; D-56;
`tests/test_skills_lazy.py:422-437` at e006f4a.

### FR-51 — Resources tool

**Statement:** `Skill.resources_tool()` MUST keep its name, description and schema, await
`resource(path)` per call, and raise `ToolError` per FR-36 for an invalid path and every
`SkillException`.

**Rationale:** Migration to the async `resource` (D-9) and model-visible failures (D-3); today the
model sees only `Tool read_resource call failed with SkillResourceMissing`
(`src/draive/tools/toolbox.py:743-749`).

**Acceptance:**

1. Given a skill without `x.md`, when the tool is called with `x.md`, then the model receives a
    response naming `x.md` and `missing`.
1. The current test `test_skill_resources_tool_preserves_binary_content`
    (`tests/test_skills.py:296`) passes.

**Source:** D-3; D-9; `src/draive/skills/types.py:361-397`.

**Depends on:** FR-36

### FR-52 — Invalid remote entries

**Statement:** `MCPSkillsClient` MUST treat as invalid, skip from listings with a warning (FR-39)
and answer `skill(uri)` with `SkillUnavailable` reason `"invalid"` for an entry that lacks `uri`,
`frontmatter` or `resources`, whose `resources` is neither an array nor `"dynamic"`, whose
`frontmatter` lacks a string `name` or `description`, whose `name` is not 1 to 64 characters of
lower-case ASCII letters, digits and hyphens, each hyphen between two letters or digits (the pattern
`^[a-z0-9]+(?:-[a-z0-9]+)*$`), whose `description` is not 1 to 1024 characters long or holds a C0,
DEL or C1 character that Python's `str.isspace()` does not treat as whitespace (U+0000 to U+0008,
U+000E to U+001B, U+007F to U+0084, U+0086 to U+009F), whose `uri` does not end in `/SKILL.md`,
whose `uri` or any file entry's URI holds a character no skill URI holds, whose file entries lack
`SKILL.md` at that URI, hold a URI not under the skill root, repeat a URI, or carry a digest not
matching `sha256:` plus 64 lower-case hexadecimal digits or a negative or non-integer `size`. The
characters no skill URI holds are the C0 (U+0000 to U+001F), DEL (U+007F) and C1 (U+0080 to U+009F)
characters, the characters of Unicode categories Zs, Zl and Zp (U+0020, U+00A0, U+1680, U+2000 to
U+200A, U+2028, U+2029, U+202F, U+205F, U+3000) and the bidirectional controls U+061C, U+200E,
U+200F, U+202A to U+202E and U+2066 to U+2069.

**Rationale:** An entry "with any value other than an array or `"dynamic"`, is invalid, and hosts
MUST NOT load it" ([R-3](#references)); the other checks follow from the required fields and formats
of [R-4](#references) and the skill root rule of [R-3](#references) (derived). D-67 applies to
remote entries the name and description rules local skills get (`src/draive/skills/types.py:791-811`
at 2cb0a1a; [R-8](#references)) and refuses control characters in URIs: the catalog and search lines
show name, description and URI as sent (`src/draive/mcp/skills/client.py:851-853` at 2cb0a1a), so a
line break there could forge lines of another server's skills, and an unbounded description rides in
every model request (OQ-24). Characters are counted as Unicode code points, as for local skills.
D-71 widens the URI rule to separators, spaces and bidirectional controls, which can forge a line or
disguise one URI as another, and refuses descriptions holding control characters, which reach the
tool descriptions; D-72 fixes the characters, keeping the whitespace controls of a description,
which the catalog collapses and a YAML folded description ends with
(`src/draive/mcp/skills/types.py:33-39`, `175-180`, `208-210`, `230-242` at fae116f).

**Acceptance:**

1. Given a listing with one valid entry and one with `resources: 5`, then `skills()` returns one
    skill and one warning is logged.
1. Given an entry whose file `skill://other/x.md` is outside root `skill://a`, then it is skipped.
1. Given a listing of one valid entry and five entries invalid in one way each (the names `Refunds`,
    `a--b` and 65 times `a`, an empty description, a description of 1,025 characters), then
    `skills()` returns the valid skill only and five warnings are logged.
1. Given an entry named 64 times `a` with a description of 1,024 characters and an entry named `a-1`
    with the description `x`, then `skills()` returns both.
1. Given an entry whose `uri` is `skill://a` followed by a line feed (U+000A) and `b/SKILL.md`, and
    another whose file entry's URI holds U+0085, then both are skipped with a warning each.
1. Given a server whose `skills/get` of `skill://Bad/SKILL.md` answers an entry named `Bad`, when
    `skill("skill://Bad/SKILL.md")` is awaited, then `SkillUnavailable` with reason `"invalid"` is
    raised; when `read_skill` is called with that URI, then the model receives a tool error naming
    the URI (FR-36).
1. Given a dynamic entry whose `uri` holds U+007F, then it is skipped with a warning.
1. Given a server listing two valid entries around one invalid entry and answering `skills/get` with
    it, the invalid entry being, one per run: an entry whose root is `skill://b` followed by U+2028
    and `- forged`, or by a space and `x`; an entry with a file entry `x` U+2029 `.md`, `x` U+202E
    `.md`, `x` U+00A0 `.md` or `x` U+3000 `.md`; a dynamic entry whose `uri` holds U+2066; an entry
    whose `description` is `B` ESC `[2J`, or `B` U+009B followed by a line feed; then `skills()`
    returns the two valid entries, `skill(uri)` of the invalid entry's URI raises
    `SkillUnavailable` with reason `"invalid"`, and the two warnings logged, one per request, hold
    no line feed and no U+007F
    (`test_entries_breaking_the_name_description_or_uri_rules_are_skipped`).
1. Given an entry whose `description` is `"The a skill.\n"` and one whose `description` is `The`
    U+0009 `b` U+000D U+000A `skill.` U+0085, then `skills()` returns both with their descriptions
    unchanged (`test_descriptions_with_whitespace_controls_are_accepted`).
1. For every code point up to U+10FFFF, `is_skill_uri` of a one-character string is `False` exactly
    for the characters no skill URI holds as defined in the statement, Zs, Zl and Zp as Python's
    `unicodedata` reports them
    (`test_skill_uris_refuse_controls_spaces_separators_and_bidirectional_controls`).

**Source:** [R-3](#references), Skill entries, Skill URIs; [R-4](#references); [R-8](#references);
D-67; D-71; D-72; `src/draive/skills/types.py:791-811` at 2cb0a1a;
`src/draive/mcp/skills/types.py:33-39`, `175-180`, `208-210`, `230-242` at fae116f.

### FR-53 — Wrapper lifetime (withdrawn)

Withdrawn by D-39: an `MCPClient` is entered once (TDS-001 FR-172), so the wrapper's caches never
cross connections (FR-24, FR-55); a call on a client that is not entered raises through FR-21.

### FR-54 — Concurrent use

**Statement:** `MCPSkillsClient`, its skills and its tools MUST give each of several concurrent
calls in one event loop the same result as when run alone.

**Rationale:** Calls can run concurrently (TDS-001 Interfaces); a verified result does not depend on
another call's progress (derived).

**Acceptance:**

1. Given two concurrent `resource("a.md")` calls on one skill, then both return the verified
    content.

**Source:** derived from FR-26 and TDS-001 NFR-5.

### FR-55 — Cache of verified files

**Statement:** For as long as it lives, `MCPSkillsClient` MUST keep the bytes of each file it
verified against a digest, keyed by URI and digest, and serve a later read of a file whose held
entry has the same URI and digest from that cache without a request.

**Rationale:** D-25 chose a cache per entering, which the single-use client makes the wrapper's
lifetime (D-39, TDS-001 FR-172); "a cached file whose digest matches the current entry can be served
without fetching it again" ([R-3](#references)). Only verified bytes enter it (FR-26); dynamic
skills have no digest and are not cached. No requirement coalesces concurrent misses on one file
(D-40); FR-54 still gives each call its verified result.

**Acceptance:**

1. Given an activated skill, when `read_skill_resource` of one file is called twice, then the server
    receives one `resources/read`.

**Source:** D-25; D-39; D-40; [R-3](#references), Integrity and verification.

**Depends on:** FR-26, TDS-001 FR-172

### FR-56 — Search tool

**Statement:** When the clients' listings hold more skills than `skills_limit`, the provider of
FR-35 MUST also return a tool `search_skills` with one required string argument `query`, whose call
obtains the clients' listings through `skills()` (FR-24, FR-65) and returns at most 20 matching
skills (FR-57), one line each with display name, description, server and URI, or the text
`No skill matches.` when none does.

**Rationale:** D-21 chose to add a search tool automatically above the limit; the result bound of 20
and the line form follow the caller's application of D-21 (main agent instruction, 2026-12-07).

**Acceptance:**

1. Given 101 skills, then the loaded tools are `read_skill` and `search_skills`.
1. Given 100 skills, then only `read_skill` is loaded.
1. Given 30 skills whose description contains `invoice`, when `search_skills(query="invoice")` is
    called, then 20 lines are returned.

**Source:** D-21.

**Depends on:** FR-57

### FR-57 — Search matching

**Statement:** `search_skills` MUST split `query` on whitespace into case-folded tokens, return the
skills whose case-folded name or description contains every token as a substring, ordered by the
number of tokens contained in the name (most first), then by display name, then by server, then by
URI, and answer an empty query with a `ToolError` asking for a query.

**Rationale:** The caller's application of D-21 asked for case-insensitive token or substring
matching over name and description with a stated order; requiring every token keeps results narrow
(derived).

**Acceptance:**

1. Given skills `pdf-forms` ("Fill PDF forms") and `invoices` ("Create PDF invoices"), when the
    query is `PDF invoice`, then only `invoices` is returned.
1. When the query is `pdf`, then `pdf-forms` comes first (its name contains the token).
1. When the query consists of three spaces, then the model receives a tool error asking for a query.

**Source:** D-21.

### FR-58 — Skills of Claude Code runs

**Statement:** `ClaudeCodeConfig` MUST have a field `skills: Sequence[Skill] = ()` whose skills the
tools bridge of a run serves through `MCPServer(skills=...)`.

**Rationale:** D-26 chose that `ClaudeCodeConfig` takes skills and the bridge serves them; Claude
Code opts in to the extension on its own side. D-64 ships the field although Claude Code 2.1.348
never asks the bridge for skills (FR-61, D-58); the guide says it has no effect for now (FR-41).

**Acceptance:**

1. Given `ClaudeCodeConfig(skills=[skill_a])` and no draive tools, when a run starts, then the
    bridge listens and its `server/discover` declares `io.modelcontextprotocol/skills`.
1. `ClaudeCodeConfig.from_json(ClaudeCodeConfig().to_json())` equals `ClaudeCodeConfig()` (no
    skills), and `to_json()` of a configuration with a skill raises `ValueError` (A-6).

**Source:** D-26; D-45; D-64; `src/draive/claude/config.py:627-816` at 6d88d83.

### FR-59 — Bridge with skills

**Statement:** The tools bridge MUST start for a run whose toolbox has a tool or whose configuration
has a skill, serve the `MCPServer` of TDS-001 FR-82 with `skills=config.skills` in its host context
of TDS-001 FR-161, and enter that server in the task of the run before its uvicorn server starts, so
that the run's timeout and cancellation interrupt the preparation of FR-17.

**Rationale:** Before this change the bridge started only with tools
(`src/draive/claude/agent.py:550-562`) and built its server from the toolbox alone
(`src/draive/claude/tools.py:136`); D-26 adds skills, and the bridge now starts with tools or skills
(`src/draive/claude/agent.py:557` at 6d88d83) and serves both (`src/draive/claude/_bridge.py:65-68`
at 6d88d83). The full constructor call is TDS-001's (D-42: no `close_timeout`, the `grace` goes to
uvicorn), and the skill entries are prepared when the bridge enters its server (FR-17, D-37). The
bridge's host task starts uvicorn without interruption, so the server is entered in the run's own
task first, where a slow loader stays interruptible and no listener exists yet (D-61;
`src/draive/claude/_bridge.py:73-90` at a682ef1).

**Acceptance:**

1. Given skills and no tools, then the `mcpServers` of the run's `initialize` control request hold
    the `draive` entry (TDS-001 FR-116).
1. Given neither, then no bridge starts.
1. Given a skill whose loader awaits for 5 s and `ClaudeCodeToolsBridge.serve` entered under a
    timeout of 0.3 s, then `TimeoutError` is raised within 2 s, the loader received the
    cancellation, no listening socket was bound and no task of the bridge is left
    (`test_the_budget_of_the_run_interrupts_preparing_the_skills`, `tests/test_claude_tools.py:852`
    at a682ef1).
1. Given the same skill and the task entering the bridge cancelled after the loader started, then
    `asyncio.CancelledError` is raised within 1 s, with the same outcome
    (`test_a_cancellation_interrupts_preparing_the_skills`, `tests/test_claude_tools.py:874` at
    a682ef1).

**Source:** D-26; D-37; D-42; D-61; D-64; `src/draive/claude/_bridge.py:73-90` at a682ef1;
`src/draive/claude/agent.py:550-562`; `src/draive/claude/tools.py:136`;
`src/draive/claude/agent.py:557` and `src/draive/claude/_bridge.py:65-68` at 6d88d83; TDS-001 FR-82,
FR-116, FR-161.

**Depends on:** TDS-001 FR-82, TDS-001 FR-116, TDS-001 FR-161

### FR-60 — Claude Code launch with skills

**Statement:** A run whose configuration has a skill MUST keep `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS`
set to `1` and omit `--disable-slash-commands` when the live check of FR-61 shows that the flag
hides skills the bridge serves, and otherwise get it as every run does, exactly when no plugin
directory is configured.

**Rationale:** Bundled skills stay off (`src/draive/claude/launch.py:649` at 6d88d83), since they
are Claude Code's own and not the run's; draive passes `--disable-slash-commands` only when no
plugin directory is configured and already omits it for plugin runs
(`src/draive/claude/launch.py:871-880` at 6d88d83), which run with the same isolated configuration
directory (`launch.py:641` at 6d88d83) and setting sources (`launch.py:564-565` at 6d88d83, default
none at `src/draive/claude/config.py:807` at 6d88d83). On Claude Code 2.1.348 the flag hides nothing
the bridge serves, since Claude Code never reaches the bridge's skills with or without it (A-5;
FR-61 as run, D-58), so the flag stays as on every run; the code keeps that rule
(`src/draive/claude/launch.py:871-880` at a682ef1). Omitting it when it hides them is derived from
D-26 (the run serves the skills): keeping it would leave the configured skills unreachable, and
rejecting such a configuration would contradict D-26. Passing it when it hides nothing follows the
rule of every run, unchanged (D-53).

**Acceptance:**

1. Given a run with skills, then its environment holds `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1`.
1. Given FR-61 recording that the flag hides served skills, then the arguments of a run with skills
    and no plugin directory lack `--disable-slash-commands`; given it recording that the flag hides
    none, as it does for 2.1.348 (D-58), then they hold it.
1. Given a run with skills and a plugin directory, then its arguments lack
    `--disable-slash-commands`.

**Source:** D-26; `src/draive/claude/launch.py:649`, `871-880` at 6d88d83. D-53; D-58;
`src/draive/claude/launch.py:871-880` at a682ef1.

**Depends on:** FR-61

### FR-61 — Live check of Claude Code skills

**Statement:** A live check MUST be run each time draive moves to, or is tested against, a Claude
Code version newer than the last version checked (2.1.348 as of version 0.12 of this document),
checking whether a Claude Code run of that version with `ClaudeCodeConfig(skills=[s])` lists `s`,
activates it and reads one of its supporting files through the bridge, and its result (version,
flags, outcome: passed or failed) recorded in this document's Unverified section; a failing check
does not hold back the skills of FR-58 (D-64).

**Rationale:** Claude Code's support of the extension is listed as beta ([R-7](#references), per
WebExplorer) and is unverified here (A-4, A-5); the caller runs the probe (D-26). Claude Code
2.1.346 never declared the extension in a live probe ([R-13](#references), D-55). The check was run
on 2026-12-16 on Claude Code 2.1.348 and failed: no `skills/list` and no `resources/read` reached
the bridge, and the model never used the skill ([R-14](#references), D-58; result in
[Unverified](#unverified)). D-64 ships the skills of FR-58 anyway, documented as without effect
(FR-41), which waives the earlier condition that the check pass before they ship (D-26), and turns
the check into a re-run; D-74 sets it to the Claude Code versions draive moves to or is tested
against, not every released version. A passing run also settles A-5 for that version, which FR-60's
rule on `--disable-slash-commands` reads.

**Acceptance:**

1. For each Claude Code version newer than 2.1.348 that draive moved to or was tested against,
    [Unverified](#unverified) holds the result of a run on it: the version, the flags and whether
    the probe's transcript shows `skills/list`, `resources/read` of `SKILL.md` and of a supporting
    file arriving at the bridge and the model's answer using the skill (passed) or not (failed).

**Source:** D-26; A-4; A-5; D-58; D-64; D-74; [R-14](#references).

### FR-62 — Activation registry

**Statement:** Each provider returned by `MCPSkillsClient.tools(...)` MUST keep its own activation
registry, mapping a server and skill URI to the activation made by its last successful `read_skill`
(the skill and, for a dynamic skill, its read count of FR-67), for the lifetime of that provider
across its `load()` calls, updated in one step with no `await` between lookup and update.

**Rationale:** D-33 places activation in the provider; the window lasts at least until the skill
leaves context ([R-3](#references)), which draive cannot observe, so it lasts as long as the
provider (derived). Each tool call reads the registry once at its start and uses the activation
found for the whole call, so concurrent calls on one event loop see either the old or the new
activation, never a mix. The single-use client (D-39) removed the clause for a client entered again.

**Acceptance:**

1. Given a provider and an activated skill, when the provider's `load()` is called again, then
    `read_skill_resource` of that skill succeeds without a new `read_skill`.
1. Given two providers from two `tools(c)` calls, when `read_skill` is called on the first, then
    `read_skill_resource` on the second tells the model to call `read_skill` first.
1. Given an activated skill, when the server's listing changes a file's digest and the cache
    expires, then `read_skill_resource` of that file still verifies against the activated entry;
    after `read_skill` again, reads verify against the new entry.

**Source:** D-33; D-39; [R-3](#references), Integrity and verification.

**Depends on:** FR-46

### FR-63 — Coalesced file reads (withdrawn)

Withdrawn by D-40: no requirement coalesces concurrent cache misses on one file; each call still
gets its own verified result (FR-54, FR-55).

### FR-64 — Directory read pages on the client

**Statement:** A directory read of FR-31 or FR-69 MUST follow `nextCursor` of
`resources/directory/read`, passing it back as `cursor`, until it is absent or repeats a cursor
already requested in the same read, answer with the children FR-70 keeps of every page received,
and, when the pages of one read together take longer than the wrapped client's `request_timeout`
seconds measured from the start of the read, fail as a loading failure (FR-34) whose `__cause__` is
an `MCPTimeout` carrying the method `resources/directory/read` and `request_timeout` as its timeout,
which the skills tools report to the model (FR-36).

**Rationale:** D-35; "when the result includes `nextCursor`, the client passes it back as `cursor`
to retrieve the next page" ([R-3](#references), Directory listing); the stop rule and the overall
deadline are TDS-001 FR-19's (D-66): without the deadline a server issuing a fresh cursor on every
page keeps the read running without end (OQ-23). A failed directory read is reported to the model
like a failed file read (`src/draive/mcp/skills/client.py:509-548`, `729-744` at 2cb0a1a).

**Acceptance:**

1. Given a server returning two pages of one child each, then the response lists both children and
    the server received two requests, the second with the first page's cursor.
1. Given a server returning `nextCursor` `"c"` twice, then reading stops after the second page.
1. Given a client with `request_timeout=0.2`, an activated skill listing `skill://a/t/x.md` and a
    server declaring `directoryRead: true` that answers every `resources/directory/read` of
    `skill://a/t` at once with one child and a `nextCursor` it never issued before, when
    `read_skill_resource(server, "skill://a/t")` is called, then within 0.25 s of the call the
    model receives a tool error naming the server, the URI and the loading failure, and no child is
    listed.

**Source:** D-35; [R-3](#references), Directory listing; TDS-001 FR-19, D-103; D-66.

**Depends on:** FR-31, FR-70

### FR-65 — Clients skipped by the skills tools

**Statement:** When `skills()` of one client raises an `MCPException` (a failed `skills/list` or a
client not entered), the provider of FR-35 MUST, in `load()` and in each `search_skills` call, log
one warning per FR-39 naming the client and the exception type, leave that client's skills out, and
use the listings of the other clients.

**Rationale:** D-36: one unavailable server does not take down the tools of the others; a later
`read_skill` of that server fails visibly through FR-36. A listing past its deadline raises
`MCPTimeout` (FR-23), an `MCPException`, so such a client is skipped too (D-66).

**Acceptance:**

1. Given clients `a` (listing fails with `MCPException`) and `b` (one skill), when the provider is
    loaded, then `read_skill`'s description lists `b`'s skill only and one warning names `a`.
1. When `read_skill(server="a", uri=u)` is called, then the model receives a tool error naming `a`.
1. Given clients `a` (`request_timeout=0.2`, a server answering every `skills/list` at once with a
    `nextCursor` it never issued before) and `b` (one skill), when the provider is loaded, then
    `load()` returns within 0.25 s plus the time of `b`'s listing, `read_skill`'s description lists
    `b`'s skill only, and one warning names `a` and `MCPTimeout`.

**Source:** D-36; D-66.

**Depends on:** FR-23, FR-35, FR-36, FR-39

### FR-66 — Wrapper over a client without the extension

**Statement:** The `MCPSkillsClient` constructor MUST raise `ValueError`, sending nothing, when its
client was not built with `MCPSkillsClient` in `extensions`.

**Rationale:** D-39: each wrapper owns its extension declaration, so a wrapper over a client lacking
it cannot be built; D-43 chose a `ValueError` at construction, found through the private check of
TDS-001 FR-173.

**Acceptance:**

1. Given `MCPClient.streamable_http(url=u)`, then `MCPSkillsClient(client)` raises `ValueError`.
1. Given `extensions=(MCPSkillsClient,)` or `extensions=(MCPSkillsClient, MCPTasksClient)`, then
    `MCPSkillsClient(client)` returns a wrapper, before and after the client is entered.

**Source:** D-39; D-43; TDS-001 FR-173.

**Depends on:** TDS-001 FR-173

### FR-67 — Read limit of a dynamic skill

**Statement:** The skills tools MUST count, per activation of a dynamic skill (FR-62), the bytes of
the `SKILL.md` its `read_skill` loaded and of every file a `read_skill_resource` call read through
it, updating the count with no `await` between its check and its update, and fail with a `ToolError`
reporting a size verification failure (FR-36), without returning the content, every read after which
the count exceeds 16,777,216 bytes.

**Rationale:** D-19 chose to apply the 16 MiB limit to the bytes actually read ([R-3](#references):
such a host "applies the total-size limit to what it actually retrieves"); D-45 places the counter
in the activation that owns the read window, so each successful `read_skill` starts a new count and
two providers never share one (D-33). Reads through a tool of `Skill.resources_tool()` are capped by
FR-68 (D-49); a direct `Skill.resource` call is not (FR-28).

**Acceptance:**

1. Given an activated dynamic skill whose `SKILL.md` has 1,000 bytes, when `read_skill_resource`
    reads files of 16,000,000 and then 777,217 bytes, then the first returns its content and the
    second fails with a tool error naming the URI and a size verification failure.
1. Given that activation, when `read_skill` of the skill succeeds again, then a read of 1,000 bytes
    returns its content.
1. Given two concurrent reads that each keep the count under the limit alone but exceed it together,
    then exactly one of them fails.

**Source:** D-19; D-45; [R-3](#references), Limits.

**Depends on:** FR-28, FR-36, FR-62

### FR-68 — Read limit of the resources tool

**Statement:** Each tool returned by a call of `Skill.resources_tool()` on a dynamic skill (FR-28)
MUST count the bytes of every file its calls read through `resource(path)` (the decoded `data` of
the returned `ResourceContent`), from zero when the tool is built and for as long as the tool
exists, updating the count with no `await` between its check and its update, and fail with a
`ToolError` reporting a size verification failure (FR-36), without returning the content, every call
after whose read the count exceeds 16,777,216 bytes.

**Rationale:** D-49 extends the 16 MiB limit on the bytes actually read ([R-3](#references), Limits)
to the resources tool, so an agent of `Agent.from_skill`, which builds one such tool per agent
(`src/draive/agents/agent.py:428`, `431`), reads a dynamic skill under the same bound as the skills
tools (FR-67). The count belongs to the tool, which owns it alone, and not to the immutable `Skill`
(D-45); the tool never sees a new activation, so its count lasts as long as it does (D-49). A
`ResourceContent` holds its bytes base64-encoded in `data` (`src/draive/resources/types.py:213`), so
the decoded length is the size of the file the extension limits. A failed read returns no bytes and
adds none; a read that takes the count past the limit adds its bytes, so every later call of the
same tool fails too, as with FR-67. A skill with a file list is verified against its entry (FR-26)
and a local or in-memory skill is not remote, so neither is counted.

**Acceptance:**

1. Given a dynamic skill and `t = skill.resources_tool()`, when `t` reads files of 16,000,000 and
    then 777,216 bytes, then both return their content, and when `t` then reads a file of 1 byte,
    the call fails with a tool error naming the path and a size verification failure and without
    the content.
1. Given that `t`, when a new tool `skill.resources_tool()` reads a file of 1,000 bytes, then it
    returns its content.
1. Given the same dynamic skill, when `skill.resource(path)` is awaited for files totalling
    16,777,217 bytes, then every read returns its content.
1. Given a new tool of a dynamic skill and two concurrent calls that each keep the count under the
    limit alone but exceed it together, then exactly one of them fails.
1. Given two agents built by `Agent.from_skill` of one dynamic skill, when reads through the first
    agent's `read_resource` tool exceed the limit, then a read of 1,000 bytes through the second
    agent's tool returns its content.
1. Given a remote skill with a file list, when its resources tool reads files totalling 16,777,217
    bytes that pass verification, then every read returns its content.

**Source:** D-49; D-45; FR-67; [R-3](#references), Limits; `src/draive/agents/agent.py:428`, `431`;
`src/draive/resources/types.py:213`.

**Depends on:** FR-28, FR-36, FR-51

### FR-69 — Directory reads of a dynamic skill

**Statement:** `read_skill_resource` of a URI under the root of an activated dynamic skill MUST send
`resources/read` of that URI first and, only when that read is answered with `-32602` and the server
declares `directoryRead: true`, send `resources/directory/read` of the same URI and answer with the
URIs and media types of the children FR-70 keeps, not filtered to a file list, answering with the
file reported missing when the directory read is also answered with `-32602`.

**Rationale:** D-23 chose directory reads on both sides. A dynamic skill has no file list to tell
directories from files, so the client learns that a URI is no file from the read's `-32602`, which
the extension defines as an unknown skill or file ([R-2](#references)); this is the clause of FR-31
v0.6 (D-54). With no file list there is nothing to filter against and no retained manifest the
listing could extend ([R-2](#references)); a child outside every activated root fails its read per
FR-47. A server not declaring `directoryRead: true` gets no directory read (FR-31), so the read's
`-32602` reports the file missing (FR-34, FR-36). FR-67 counts the bytes of files, so a listing adds
nothing to the read count (derived).

**Acceptance:**

1. Given an activated dynamic skill `skill://a/SKILL.md` on a server declaring `directoryRead: true`
    that answers `resources/read` of `skill://a/t` with `-32602` and its directory read with
    `skill://a/t/x.md` (`text/markdown`) and `skill://a/t/u` (`inode/directory`), when
    `read_skill_resource(server, "skill://a/t")` is called, then the response lists both children
    with their media types, and the server received `resources/read` and then
    `resources/directory/read` of `skill://a/t`.
1. Given the same skill, when `read_skill_resource(server, "skill://a/t/x.md")` returns the file,
    then the server received no `resources/directory/read`.
1. Given the same skill and a server answering both requests for `skill://a/missing` with `-32602`,
    then the response reports the file missing.
1. Given a dynamic skill on a server not declaring `directoryRead`, when `resources/read` of
    `skill://a/t` is answered with `-32602`, then the response reports the file missing and the
    server received no `resources/directory/read`.
1. Given an activated dynamic skill whose read count is 1,000 bytes, when a directory read of FR-69
    answers, then the count stays 1,000 bytes.

**Source:** D-23; D-54; [R-2](#references), errors table; [R-3](#references), Directory listing.
D-72.

**Depends on:** FR-31, FR-34, FR-36, FR-47, FR-67, FR-70

### FR-70 — Invalid directory children

**Statement:** A directory read of FR-31 or FR-69 MUST skip each child of a
`resources/directory/read` page whose `uri` holds a character no skill URI holds (FR-52) or whose
`mimeType` holds a C0 (U+0000 to U+001F), DEL (U+007F) or C1 (U+0080 to U+009F) character, logging
one warning per skipped child that names the client and the rule broken and holds none of those
characters (FR-39), and keep the other children of the page in their order.

**Rationale:** D-71 checks the children of directory listings, which reach the model in the response
of `read_skill_resource`; D-72 applies the URI rule of FR-52 to their URIs and the control
characters to `mimeType`. A dynamic skill's listing is not filtered against a file list (FR-69), so
without the check a server could place forged lines in the response; one invalid child does not hide
the others, as one invalid entry does not hide a listing (FR-52)
(`src/draive/mcp/skills/types.py:245-258`, `src/draive/mcp/skills/client.py:555-570` at fae116f).

**Acceptance:**

1. Given an activated dynamic skill `skill://a/SKILL.md` on a server declaring `directoryRead: true`
    whose directory read of `skill://a/t` answers a first page with `skill://a/t/x.md`
    (`text/markdown`), `skill://a/t/y` U+000A `- forged.md`, `skill://a/t/z` U+202E `.md` and
    `skill://a/t/u` with `mimeType` `inode/directory` ESC `[2J`, and a second page with
    `skill://a/t/w.md` (`text/plain`), when `read_skill_resource(server, "skill://a/t")` is called,
    then the response lists `skill://a/t/x.md` and `skill://a/t/w.md` with their media types, in
    that order.
1. Given an activated skill listing `skill://b/t/x.md` and `skill://b/t/y.md` on the same server,
    whose directory read of `skill://b/t` answers `skill://b/t/x.md` with `mimeType` `text/` U+009B
    `markdown` and `skill://b/t/y.md` with `text/markdown`, when
    `read_skill_resource(server, "skill://b/t")` is called, then the response lists
    `skill://b/t/y.md` only.
1. After both reads, four warnings naming a skipped child were logged, none holding a line feed or
    ESC (`test_directory_children_with_invalid_uris_or_mime_types_are_skipped`).

**Source:** D-71; D-72; `src/draive/mcp/skills/types.py:245-258`,
`src/draive/mcp/skills/client.py:555-570` at fae116f.

**Depends on:** FR-39, FR-52

### NFR-1 — Strict typing and `State` rules

**Statement:** The new and changed modules MUST pass `make lint` (Ruff, Bandit, Pyright strict) with
no ignore added and without `from __future__ import annotations` in any module defining `State`.

**Rationale:** D-5; postponed annotations empty `State` fields (TDS-001 NFR-2).

**Acceptance:**

1. `make lint` passes; `rg -n "from __future__ import annotations" src/draive/skills src/draive/mcp`
    finds nothing.

**Source:** D-5; TDS-001 NFR-1, NFR-2.

### NFR-2 — Digests on the event loop

**Statement:** SHA-256 of skill files MUST be computed inline on the event loop, over whole files.

**Rationale:** D-22 chose inline hashing, a deliberate exception to "Never block the event loop with
synchronous long-running operations" (`AGENTS.md`, Concurrency & Async; C-9): the server hashes once
per entering of the server (FR-17) and the client once per file read (FR-26).

**Acceptance:**

1. No `asyncio.to_thread`, executor or thread is used by `src/draive/mcp/skills`.

**Source:** D-22; `AGENTS.md`, Concurrency & Async.

### NFR-3 — Type-specific helpers on the class

**Statement:** Public helpers of the skill and MCP skills types MUST be class or static methods of
those types, with private helpers as module functions.

**Rationale:** D-5.

**Acceptance:**

1. `MCPSkillsClient.tools` is a static method; no public module-level function is added to
    `draive.skills` or `draive.mcp`.

**Source:** D-5; TDS-001 NFR-7.

## Security and failure modes

### Trust boundaries

| Boundary                          | Trusted side    | Rule                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Remote server → `MCPSkillsClient` | the client      | Entries are validated (FR-52); content is verified (FR-26, FR-27, FR-44); a digest match is not a security boundary ([R-3](#references)). Frontmatter with YAML anchors or aliases is refused before any expansion (FR-27, D-65); paged listings and directory reads end at one overall deadline (FR-23, FR-64, D-66); frontmatter above 65,536 bytes is refused unparsed and its closing line searched only within a window the cap bounds, frontmatter nested deeper than 8 nodes is refused while parsing (FR-27, D-70, D-77); names, descriptions and URIs shown in the catalog pass the Agent Skills rules, descriptions hold no control character but whitespace and URIs no control, space, separator or bidirectional control (FR-52, D-67, D-72); directory children breaking the URI rule or with a control character in `mimeType` are skipped (FR-70). |
| Skill content → model             | the application | Through the skills tools, content reaches the model only as tool responses (FR-33); `Agent.from_skill` of a remote skill makes its verified body the instructions, an explicit choice of the developer (FR-38); nothing is executed or granted (FR-32).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Client → `MCPServer` skills       | the server      | Only files of served skills are read (FR-9) and only their directories listed (FR-12); loader errors are not sent (FR-16); no entry is served that its draive clients would refuse for its file URIs or description (FR-15, D-73, D-78).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `MCPServer` skills → Claude Code  | the application | Skills given in `ClaudeCodeConfig.skills` are served to the run's Claude Code only through the bridge (FR-58, FR-59); bundled skills stay disabled (FR-60).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

### Failure modes

| Failure                                                                                                                                                                                                                | What happens                                                                                                               | Requirement                |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| Server does not declare the extension                                                                                                                                                                                  | Empty listing; `SkillUnavailable("unsupported")` by URI.                                                                   | FR-21                      |
| Unknown `revision`                                                                                                                                                                                                     | As not declared.                                                                                                           | FR-22                      |
| Invalid entry                                                                                                                                                                                                          | Skipped with a warning; `SkillUnavailable("invalid")` by URI.                                                              | FR-52                      |
| Entry with a name or description outside the Agent Skills rules, a description holding a control character other than whitespace, or a URI holding a character no skill URI holds                                      | Skipped with a warning; `SkillUnavailable("invalid")` by URI.                                                              | FR-52                      |
| Directory child whose URI holds a character no skill URI holds or whose `mimeType` holds a control character                                                                                                           | Skipped with a warning; the other children answered.                                                                       | FR-70                      |
| Unknown skill URI                                                                                                                                                                                                      | `SkillUnavailable("not_served")`.                                                                                          | FR-43                      |
| Digest, size, frontmatter, unlisted file                                                                                                                                                                               | `SkillVerificationFailed`; content unused; entry refreshed, no retry.                                                      | FR-26, FR-27, FR-44, FR-45 |
| Remote frontmatter holding a YAML anchor or alias                                                                                                                                                                      | `SkillVerificationFailed("frontmatter")` before any alias is expanded; entry refreshed, no retry.                          | FR-27, FR-45               |
| Remote frontmatter larger than 65,536 bytes                                                                                                                                                                            | `SkillVerificationFailed("frontmatter")` without parsing; entry refreshed, no retry.                                       | FR-27, FR-45               |
| Remote frontmatter nested deeper than 8 nodes, or without a closing line within 131,079 characters                                                                                                                     | `SkillVerificationFailed("frontmatter")`, the former while parsing, the latter without parsing; entry refreshed, no retry. | FR-27, FR-45               |
| Remote frontmatter of the slowest shape accepted (flow lists nesting 8 nodes up to 65,536 bytes)                                                                                                                       | Parsed in about 0.40 s on the event loop: once per `read_skill` call, twice per `instructions()` of a remote skill (C-10). | FR-27, FR-35, FR-49        |
| Listing pages past the client's `request_timeout` together                                                                                                                                                             | `MCPTimeout` with `skills/list`; nothing cached; the skills tools skip the client with a warning.                          | FR-23, FR-65               |
| Directory read pages past the client's `request_timeout` together                                                                                                                                                      | Loading failure with `MCPTimeout` as cause, reported to the model.                                                         | FR-64, FR-36               |
| Transport failure, timeout                                                                                                                                                                                             | `SkillLoadingFailed` with the `MCPException` as cause.                                                                     | FR-34                      |
| Loader failure on the server                                                                                                                                                                                           | `-32603` `Internal error`, logged by type.                                                                                 | FR-16                      |
| Local file changed after loading                                                                                                                                                                                       | New bytes returned; a changed name or description fails.                                                                   | FR-48, FR-49               |
| Failures inside the tools                                                                                                                                                                                              | `ToolError` visible to the model.                                                                                          | FR-36, FR-51               |
| One client's listing fails in the tools                                                                                                                                                                                | Client skipped with a warning; its skills fail visibly later.                                                              | FR-65                      |
| Dynamic skill reads beyond 16,777,216 bytes in one activation of the skills tools                                                                                                                                      | `ToolError` reporting a size verification failure; no content.                                                             | FR-67                      |
| Dynamic skill reads beyond 16,777,216 bytes through one tool of `Skill.resources_tool()`                                                                                                                               | `ToolError` reporting a size verification failure; no content; every later call of that tool fails too.                    | FR-68                      |
| Directory read of an unknown or file URI (server)                                                                                                                                                                      | `-32602`.                                                                                                                  | FR-12                      |
| Directory read on a server without `directoryRead`                                                                                                                                                                     | Model told listing is not available; no request.                                                                           | FR-31                      |
| Directory read of a dynamic skill whose URI is answered `-32602` by both reads                                                                                                                                         | File reported missing to the model.                                                                                        | FR-69                      |
| Empty `search_skills` query                                                                                                                                                                                            | `ToolError` asking for a query.                                                                                            | FR-57                      |
| `skills_limit` below 1                                                                                                                                                                                                 | `ValueError` from `MCPSkillsClient.tools`.                                                                                 | FR-35                      |
| Dynamic skill, a skill file at an exact URI of the server, a skill file whose URI holds a character no skill URI holds, or a skill description holding a control character other than whitespace, given to `MCPServer` | `ValueError` from the constructor.                                                                                         | FR-15                      |
| Entering cancelled or timed out while a loader runs                                                                                                                                                                    | The loader is interrupted; the cancellation or timeout propagates; no serving state, and in the bridge no listener.        | FR-17, FR-59               |
| Skill loader or frontmatter failure when the server is entered                                                                                                                                                         | Entering fails with the loader's exception or `ValueError`; no serving state.                                              | FR-17                      |
| Served frontmatter holding a YAML anchor or alias                                                                                                                                                                      | Entering fails with `ValueError` before any alias is expanded; no serving state.                                           | FR-10, FR-17               |
| Served frontmatter larger than 65,536 bytes, without a closing line within 131,079 characters, or nesting nodes deeper than 8                                                                                          | Entering fails with `ValueError`, the first two without parsing, the last while parsing; no serving state.                 | FR-10, FR-17               |
| Same, in the Claude Code bridge                                                                                                                                                                                        | `ClaudeCodeUnavailable` before launch (TDS-001 FR-129).                                                                    | FR-17, FR-59               |
| Wrapper over a client without the extension                                                                                                                                                                            | `ValueError` from the constructor.                                                                                         | FR-66                      |
| Call on a client not entered                                                                                                                                                                                           | The `MCPException` of `MCPClient.description`.                                                                             | FR-21                      |

## Compatibility and migration

The project is pre-release (D-4): the eager `Skill` is replaced, not kept.

| Changed API                                   | Before                                                                  | After                                                                                                                                                  |
| --------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Skill.instructions`                          | field `ModelInstructions`                                               | `async instructions() -> ModelInstructions` (FR-49)                                                                                                    |
| `Skill.resource`                              | `(path) -> SkillResource`                                               | `async (path) -> ResourceContent` (FR-37)                                                                                                              |
| `SkillResource.content`                       | field `ResourceContent`                                                 | removed; `SkillResource` is path and meta (FR-37)                                                                                                      |
| `SkillResource.of`                            | `(path, *, content, meta=None)` (`src/draive/skills/types.py:122-155`)  | `(path, *, meta=None)`, normalizing the path as today; callers passing content give it to `Skill.of(files=...)` instead (derived from FR-37 and NFR-3) |
| `Skill.resource` of a path not listed         | `SkillResourceMissing`                                                  | the same for local and in-memory skills; `SkillVerificationFailed("unlisted")` for remote skills with a file list (D-28)                               |
| `ParsedSkillFile`, `ParsedFrontmatter`        | module-level, not exported (`types.py:436`, `456`)                      | kept as they are; FR-49 parses with them, and FR-10 and FR-27 parse the full mapping per [Frontmatter values](#frontmatter-values)                     |
| `Skill` serialization                         | `serializable=True`                                                     | not serializable (holds a loader, D-45)                                                                                                                |
| `Skill` equality                              | fields compared, all data                                               | the loader compared by identity: two `Skill`s built separately, also from one directory, are not equal (D-45)                                          |
| `Skill.of`                                    | fields and resources with content                                       | `(name, /, *, description, instructions, files={}, meta=None)`, renders `SKILL.md` (FR-50)                                                             |
| `SkillLoadingFailed`                          | `(source: Path, /)`, `skill` from the directory name (`types.py:69-79`) | `(skill: str, *, source: str)`, also for MCP failures (FR-34)                                                                                          |
| `MCPServer`                                   | no skills                                                               | `skills: Iterable[Skill] = ()`, entries prepared on entering the server (D-11, D-37; TDS-001 FR-131, FR-154)                                           |
| `ClaudeCodeConfig`                            | no skills; storable in a `ConfigurationRepository`                      | `skills: Sequence[Skill] = ()` (FR-58); not storable while it holds skills (A-6, D-45); no effect on Claude Code 2.1.348 (D-64)                        |
| `ClaudeCodeToolsBridge.serve`                 | toolbox only                                                            | toolbox and skills (FR-59; TDS-001 FR-82)                                                                                                              |
| `Skill.resources_tool()` over a dynamic skill | no remote skills                                                        | each returned tool caps the bytes it reads at 16 MiB for as long as it exists; `Skill.resource` stays uncapped (FR-68, D-49)                           |

Callers to migrate, found by `rg` over the repository at 4fa0d24:

| Caller                                                                                | Uses                                                       | Requirement         |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------- |
| `src/draive/agents/agent.py:419-439`                                                  | `skill.instructions`, `skill.resources_tool()`             | FR-38, FR-51, FR-68 |
| `tests/test_skills.py` (16 tests)                                                     | `Skill.of`, `SkillResource.of`, `resource`, `instructions` | FR-40, FR-50        |
| `tests/test_skills_types_hardening.py:11-59`                                          | `instructions`, `has_resource`, `SkillResource.of`         | FR-40               |
| `tests/test_core_skills_symlinked_paths.py:10-28`                                     | `instructions`                                             | FR-40               |
| `tests/test_core_misc_s18.py:18`, `77-95`                                             | `ParsedSkillFile.from_file`, `from_directory`              | FR-40               |
| `tests/test_agents.py:370-386`                                                        | `Skill.of`                                                 | FR-40, FR-50        |
| `docs/guides/Skills.md`, `docs/guides/Agents.md:506-507` (from_skill), `llms.txt:100` | eager API                                                  | FR-41               |
| `skills/draive/references/workflows.md:104`, `115`, `149`                             | `Agent.from_skill`                                         | FR-41               |
| `skills/draive/references/generation.md:238-262`                                      | `Skill.of`, `resource(...).content`, `resources_tool`      | FR-41               |
| `src/draive/claude/agent.py:550-562`, `src/draive/claude/tools.py:101-136`            | bridge start and server construction                       | FR-59               |
| `docs/guides/ClaudeCode.md`                                                           | bridge and launch flags                                    | FR-41               |

At 4fa0d24 the Claude Code and Codex integrations do not use `Skill`
(`src/draive/claude/launch.py:622`, `src/draive/codex/config.py:810`, `836`); Claude Code gains
skills through FR-58 to FR-60 (D-26), which Claude Code 2.1.348 does not use (D-58, D-64), and Codex
is unchanged (a non-goal). Rollback is reverting the change; no data is persisted.

## Coverage

Columns as in [TDS-001 Coverage](TDS-001-mcp-core.md#coverage): **N** normal path; **In** input
classes; **Err** errors; **Conc** concurrency; **Int** interruption and restart; **St** states;
**Lim** limits; **Sec** security; **Cfg** configuration; **Obs** observability; **Mig**
compatibility and migration; **Life** resource lifecycle. "DM" refers to [Data model](#data-model).

| Row                          | N                                              | In                                                                                             | Err                           | Conc                                 | Int                                                                                    | St                                            | Lim                                                                                                                                                                                                       | Sec                                                           | Cfg                                | Obs                                                  | Mig          | Life                                            |
| ---------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------- | ----------------------------- | ------------------------------------ | -------------------------------------------------------------------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ---------------------------------- | ---------------------------------------------------- | ------------ | ----------------------------------------------- |
| Server declaration           | FR-1, FR-2                                     | FR-15 (exact URIs, URI characters, dynamic skills; descriptions with control characters, D-78) | FR-15                         | N/A: fixed at construction           | N/A: stateless per request                                                             | N/A: no state                                 | N/A: constant                                                                                                                                                                                             | FR-11; FR-15 (no entry its draive clients refuse, D-73, D-78) | FR-12                              | TDS-001 FR-73                                        | FR-41        | N/A: allocates nothing                          |
| `skills/list` (server)       | FR-4, FR-6                                     | FR-4                                                                                           | FR-16                         | N/A: read-only over fixed skills     | TDS-001 FR-22 (cancelled handler)                                                      | FR-17                                         | FR-13                                                                                                                                                                                                     | FR-11, FR-14                                                  | FR-8                               | FR-16                                                | FR-40        | FR-17                                           |
| `skills/get` (server)        | FR-5                                           | FR-5                                                                                           | FR-5, FR-16                   | N/A: read-only                       | TDS-001 FR-22                                                                          | FR-17                                         | FR-13                                                                                                                                                                                                     | FR-11                                                         | FR-8                               | FR-16                                                | FR-40        | FR-17                                           |
| Skill files (server)         | FR-9                                           | FR-9                                                                                           | FR-16                         | N/A: each read independent           | TDS-001 FR-22                                                                          | N/A: no state                                 | TDS-001 FR-40                                                                                                                                                                                             | FR-9                                                          | FR-9 (not listed)                  | FR-16                                                | FR-40        | N/A: loader per call                            |
| Entries and digests (server) | FR-6, FR-7                                     | FR-10 (anchors and aliases refused, D-65; nesting deeper than 8 nodes, D-77)                   | FR-16                         | NFR-2                                | FR-17 (entering task cancellable, D-61; own scope, D-62)                               | FR-17, DM skill entries on the server         | FR-13; FR-10 (frontmatter of 65,536 bytes at most, D-70; closing line within 131,079 characters and 8 nodes deep at most, D-77)                                                                           | FR-14                                                         | N/A: no setting                    | FR-16                                                | N/A: new     | FR-17 (entries go with the serving state)       |
| Client declaration           | FR-20                                          | FR-22                                                                                          | FR-21, FR-66                  | N/A: constant                        | N/A: per request                                                                       | TDS-001 FR-150 (inactive after discovery)     | N/A: constant                                                                                                                                                                                             | FR-20 (opt-in)                                                | FR-20                              | N/A: nothing to report                               | N/A: new     | N/A: allocates nothing                          |
| Listing (client)             | FR-23                                          | FR-52 (names, descriptions, URIs, D-67, D-72)                                                  | FR-21, FR-34                  | FR-54                                | FR-24 (only complete listings cached)                                                  | FR-24, TDS-001 FR-172                         | FR-29; FR-23 (overall paging deadline, D-66)                                                                                                                                                              | FR-52                                                         | N/A: no setting                    | FR-39                                                | N/A: new     | FR-24 (cache owned by the wrapper)              |
| Load by URI (client)         | FR-43                                          | FR-52                                                                                          | FR-43                         | FR-54                                | FR-24                                                                                  | FR-24                                         | FR-29                                                                                                                                                                                                     | FR-30                                                         | N/A: no setting                    | FR-39                                                | N/A: new     | FR-24                                           |
| Remote file read             | FR-26                                          | FR-44; FR-27 (nesting deeper than 8 nodes, D-77)                                               | FR-26, FR-34                  | FR-54                                | FR-26 (nothing returned unless verified)                                               | DM client skill state                         | FR-29                                                                                                                                                                                                     | FR-25, FR-32                                                  | N/A: no setting                    | FR-39                                                | N/A: new     | FR-46                                           |
| Activation (`read_skill`)    | FR-35                                          | FR-30, FR-36                                                                                   | FR-27, FR-36                  | FR-54                                | FR-26                                                                                  | FR-62                                         | FR-35 (skills limit; one parse of `SKILL.md` per call, D-77)                                                                                                                                              | FR-33; FR-52 (no forged catalog lines, D-67)                  | FR-35, FR-56 (`skills_limit`)      | FR-39                                                | N/A: new     | FR-62                                           |
| `read_skill_resource`        | FR-47                                          | FR-44, FR-47                                                                                   | FR-36                         | FR-54                                | FR-26                                                                                  | FR-62                                         | FR-29                                                                                                                                                                                                     | FR-33, FR-44                                                  | N/A: no setting                    | FR-39                                                | N/A: new     | FR-62                                           |
| Dynamic entries              | FR-28                                          | FR-52                                                                                          | FR-28, FR-67                  | FR-67 (one-step count update), FR-54 | FR-28                                                                                  | FR-62, FR-67                                  | FR-67, FR-68 (reads through the resources tool); a direct `Skill.resource` read is not capped (D-49, FR-28)                                                                                               | FR-28                                                         | N/A: no setting                    | FR-39                                                | N/A: new     | FR-67 (count lives with its activation)         |
| Local `Skill`                | FR-48                                          | FR-37                                                                                          | FR-48, FR-49                  | FR-37 (loader concurrent)            | N/A: no persisted state                                                                | N/A: immutable                                | N/A: no limit today, unchanged                                                                                                                                                                            | FR-32                                                         | N/A: no setting                    | N/A: unchanged                                       | FR-48        | FR-48 (file opened per read)                    |
| In-memory `Skill`            | FR-50                                          | FR-50                                                                                          | FR-50                         | FR-37                                | N/A: memory only                                                                       | N/A: immutable                                | N/A: in memory                                                                                                                                                                                            | FR-32                                                         | N/A: no setting                    | N/A: unchanged                                       | FR-50        | FR-50                                           |
| `instructions()`             | FR-49                                          | FR-49                                                                                          | FR-49, FR-27                  | FR-54                                | N/A: no state                                                                          | N/A: no state                                 | FR-27 (remote: anchors and aliases refused before expansion, D-65; frontmatter of 65,536 bytes at most, D-70; 8 nodes deep at most, D-77; two parses when remote, C-10); local: no limit today, unchanged | FR-33                                                         | N/A: no setting                    | FR-39                                                | FR-49        | N/A: allocates nothing                          |
| `Agent.from_skill`           | FR-38                                          | FR-38                                                                                          | FR-38                         | N/A: per turn                        | FR-38 (read per turn)                                                                  | N/A: no state                                 | FR-68 (through its resources tool)                                                                                                                                                                        | FR-33                                                         | N/A: unchanged                     | N/A: unchanged                                       | FR-38        | FR-38                                           |
| `resources_tool`             | FR-51                                          | FR-51                                                                                          | FR-51, FR-68                  | FR-37, FR-68 (one-step count update) | N/A: per call                                                                          | FR-68 (the tool's count over a dynamic skill) | FR-68 (16 MiB per tool over a dynamic skill)                                                                                                                                                              | FR-32                                                         | FR-51 (name, description)          | N/A: toolbox records                                 | FR-51, FR-68 | FR-68 (the count lives with the tool)           |
| Wrapper lifecycle            | FR-66                                          | FR-66 (client without the extension)                                                           | FR-21, FR-66                  | FR-54                                | TDS-001 FR-172 (client entered once)                                                   | TDS-001 FR-172                                | N/A: no limit applies to wrappers                                                                                                                                                                         | N/A: no data                                                  | FR-20 (`extensions` of the client) | N/A: nothing to report                               | N/A: new     | FR-24, FR-55 (caches released with the wrapper) |
| Directory reads (server)     | FR-12                                          | FR-12                                                                                          | FR-12, FR-11                  | N/A: read-only over prepared trees   | TDS-001 FR-22                                                                          | FR-17                                         | FR-12 (one page)                                                                                                                                                                                          | FR-12 (skill directories only)                                | FR-12 (`directoryRead`)            | N/A: answered from prepared trees, no failure to log | N/A: new     | FR-17                                           |
| Directory reads (client)     | FR-31, FR-69                                   | FR-31, FR-69, FR-70 (invalid children skipped, D-72)                                           | FR-31, FR-36, FR-69           | FR-54                                | N/A: per call, nothing kept                                                            | FR-46                                         | FR-64 (cursor cycle stop and overall deadline, D-66)                                                                                                                                                      | FR-31 (filtered to the entry), FR-70                          | FR-31 (server's `directoryRead`)   | FR-39                                                | N/A: new     | N/A: allocates nothing                          |
| `search_skills`              | FR-56                                          | FR-57                                                                                          | FR-57                         | FR-54                                | N/A: per call                                                                          | N/A: no state                                 | FR-56 (20 results)                                                                                                                                                                                        | FR-25, FR-33                                                  | FR-35 (`skills_limit`)             | N/A: toolbox records                                 | N/A: new     | N/A: allocates nothing                          |
| Verified-file cache          | FR-55                                          | FR-55                                                                                          | FR-26 (failures not cached)   | FR-54 (misses not coalesced, D-40)   | TDS-001 FR-172                                                                         | TDS-001 FR-172                                | FR-29, FR-55 (unbounded per wrapper, A-7)                                                                                                                                                                 | FR-26, FR-55 (keyed by digest)                                | N/A: no setting                    | N/A: nothing to report                               | N/A: new     | FR-45, FR-55 (released with the wrapper)        |
| Claude Code bridge skills    | FR-58, FR-59 (shipped while FR-61 fails, D-64) | FR-58                                                                                          | FR-17, FR-59 (TDS-001 FR-129) | N/A: one bridge per run              | FR-17, FR-59 (prepared in the run's task, interrupted by its timeout and cancellation) | FR-59                                         | FR-13                                                                                                                                                                                                     | FR-32, FR-60                                                  | FR-58, FR-60                       | FR-61 (re-run on newer Claude Code versions, D-74)   | FR-41        | FR-59 (TDS-001 FR-161)                          |
| Activation registry          | FR-62                                          | FR-47                                                                                          | FR-36, FR-47                  | FR-62 (one-step update)              | FR-62 (provider lifetime)                                                              | DM activation states, FR-62                   | N/A: one entry per server and URI                                                                                                                                                                         | FR-33, FR-62 (never shared)                                   | N/A: no setting                    | N/A: tool calls recorded by the toolbox              | N/A: new     | FR-62; FR-41 (one provider per agent, D-68)     |
| Skipped clients              | FR-65                                          | FR-65                                                                                          | FR-65, FR-36                  | FR-54                                | FR-65 (client not entered)                                                             | N/A: no state                                 | N/A: per client                                                                                                                                                                                           | N/A: no data crosses                                          | N/A: no setting                    | FR-39, FR-65                                         | N/A: new     | N/A: allocates nothing                          |

## Open questions

No question is open. OQ-1 to OQ-4 are resolved by D-8 to D-11, OQ-5 to OQ-19 by D-12 to D-26, OQ-20
by D-49, OQ-21 to OQ-25 by D-64 to D-68 (round 11, 2026-12-16) and OQ-26 by D-78 (round 13,
2026-12-16); each is kept below as asked, as the record of the decision. D-82 and D-83 answer
questions the main agent asked outside this section on 2026-12-18, kept with their answers in
[Decisions](#decisions). The "Why it matters" lines name the requirements as they stood when the
question was asked.

### OQ-1 — Adoption of a Beta extension

**Resolved** by [D-8](#decisions) on 2026-12-07. The question as asked:

- **Header:** Beta ext
- **Question:** The MCP Skills extension is Beta (its SEP is Final, but breaking changes remain
    possible) and MCP says extensions are off until the developer opts in; should draive implement
    it now, and if so, on by default or opt-in?
- **Why it matters:** Blocks every requirement. The project leaves experimental features off
    (TDS-001 D-5) but puts new features on by default (D-4); Beta is not Experimental
    ([R-1](#references)), and MCP requires a developer opt-in for every extension
    ([R-1](#references); C-1, C-2).
- **Options:**
    - **Implement, on by default** — every `MCPClient` declares the extension and every `MCPServer`
        given skills serves it; giving skills to a server is the developer's opt-in on that side, but
        a client opts in without being asked, against [R-1](#references); the client extension then
        has `unsupported="core"`, since with `"reject"` entering would fail against every server
        without skills (TDS-001 FR-150).
    - **Implement, opt-in per side** — a client declares it only when configured to, a server serves
        it only when given skills; matches [R-1](#references), against D-4.
    - **Document only** — no implementation until the extension leaves Beta; the documentation names
        it as not supported; the rest of this specification is withdrawn.
- **Recommendation:** none; the cited rules point in different directions.

### OQ-2 — Model of remote skills

**Resolved** by [D-9](#decisions) on 2026-12-07. The question as asked:

- **Header:** Skill model
- **Question:** A remote skill's files may only be fetched when needed ("Hosts MUST NOT retrieve
    files ahead of need"), but today's `Skill` holds every file's content in memory; how should
    draive represent a remote skill?
- **Why it matters:** Blocks FR-14, FR-25, FR-34, FR-37, FR-38, FR-42 and the interfaces. `Skill` is
    eager (`src/draive/skills/types.py:268-285`) and `Skill.resource` is synchronous
    (`types.py:310-340`), so a remote skill cannot be a `Skill` without fetching ahead of need
    ([R-5](#references)).
- **Options:**
    - **One lazy `Skill`** — `Skill` holds file references and reads them through an async
        `resource(path)` backed by a loading function (in memory, from disk or from MCP); local skills
        stop reading files on load; every caller of `resource` and `has_resource` migrates.
    - **Two types, one protocol** — `Skill` stays eager; a new remote skill type holds the manifest
        and an async reader bound to its `MCPClient`; `Agent.from_skill` and the presentation take a
        shared skill protocol or a union of both types.
    - **Content as variants** — `SkillResource` holds either loaded content or a remote reference
        (uri, digest, size), two `State` variants; `Skill` keeps one type, its `resource` becomes
        async, and a loaded skill never holds a reference.
- **Recommendation:** none.

### OQ-3 — Presentation to the model

**Resolved** by [D-10](#decisions) on 2026-12-07. The question as asked:

- **Header:** Presenting
- **Question:** How should skills reach the model: a catalog of skill names, descriptions and
    identities in the instructions with tools to activate a skill and read its files, the catalog in
    a tool's description instead, or one agent per skill?
- **Why it matters:** Blocks FR-25, FR-33, FR-35, FR-36 and FR-38. draive today presents no catalog:
    `Agent.from_skill` turns one skill into the agent's instructions
    (`src/draive/agents/agent.py:435`). Progressive disclosure loads name and description up front,
    the body on activation and files on need ([R-8](#references)); reading `SKILL.md` does not
    activate a skill ([R-3](#references), Reading). Whatever the option, a remote skill is addressed
    by its originating server and `SKILL.md` URI, never by name alone: "Hosts **MUST** preserve both
    server identity and URI in registries, approvals, and caches" ([R-2](#references)) and the
    registry is keyed "never by name" ([R-3](#references)). Ask OQ-2 together with OQ-3: the third
    option needs lazy instructions.
- **Options:**
    - **Catalog in instructions** — a helper renders each skill's name, description, server and URI
        into the instructions, and the toolbox gets an activation tool taking server and URI that
        returns the verified `SKILL.md` body, and a read tool taking server and URI for supporting
        files; the caller composes the instructions. Matches the SEP's non-normative host sketch
        ([R-3](#references), Hosts: End-to-End Integration).
    - **Catalog in a tool** — the activation tool's description lists each skill's name, description,
        server and URI, and its arguments are server and URI, plus the read tool; works through a
        `ToolsProvider` with no change to instructions; the description grows with the catalog.
    - **One agent per skill** — each skill becomes an agent per `Agent.from_skill` and reaches the
        model through `AgentsGroup` delegation by name and description; feasible only if OQ-2 makes
        the instructions lazy, since `Agent.from_skill` reads `skill.instructions` at construction
        (`src/draive/agents/agent.py:435`) and building agents from a listing would otherwise fetch
        every `SKILL.md` ahead of need ([R-3](#references)).
- **Recommendation:** none; the SEP's sketch is "illustrative, not prescriptive"
    ([R-3](#references)).

### OQ-4 — Plug-in points in the MCP core

**Resolved** by [D-11](#decisions) on 2026-12-07. The question as asked:

- **Header:** Core hooks
- **Question:** TDS-001 cannot contribute skill files as resources to every client or hand a skills
    state to the caller of an entered `MCPClient`; should the core gain these hooks, or should
    skills sit beside the core without changing it?
- **Why it matters:** Blocks FR-1, FR-2, FR-9, FR-20, FR-23, FR-24 and FR-42 (RQ-1, RQ-2, RQ-4). A
    wrapper of `resources/read` runs only for clients declaring the extension (TDS-001 FR-70,
    FR-87), while "A client that does not implement this extension sees `skill://` resources as
    ordinary resources, which they are" ([R-3](#references)); so wrapping `resources/read` alone is
    not an option.
- **Options:**
    - **Core hooks** — `MCPServerExtension` gains resources served to every client and counted by
        FR-57, and a client extension can return a state on entering; TDS-001 changes in a follow-up
        (RQ-1, RQ-2, RQ-4).
    - **Server parameter, client wrapper** — `MCPServer` takes `skills` and derives both the extension
        and the skill files from them (one owner, the skills), a TDS-001 change limited to the server;
        on the client a skills wrapper over an entered `MCPClient` uses `MCPClient.request` and
        `description`, with no core change.
    - **No core change** — a server helper derives from the skills both the extension and the
        `Resource` values the caller passes to `MCPServer` (the skills stay the one owner, the
        resources a derived copy the caller is not to edit); the client wrapper as above.
- **Recommendation:** none.

### OQ-5 — Dynamic remote skills

**Resolved** by [D-19](#decisions) on 2026-12-07. The question as asked:

- **Header:** Dynamic
- **Question:** Should a draive `MCPSkillsClient` load remote skills marked
    `"resources": "dynamic"`, whose files carry no digest to verify, or decline them?
- **Why it matters:** Blocks FR-28. "Hosts MAY decline to load such skills"; a dynamic skill "offers
    no content integrity and cannot be content-bound" ([R-3](#references), Skill entries). Loading
    one needs a second remote-skill variant without a held file list, so FR-44's restriction to
    listed URIs cannot apply to it.
- **Options:**
    - **Decline** — dynamic entries are left out of `skills()` and the catalog, and `skill(uri)` of
        one raises `SkillUnavailable` reason `"declined"`, with a warning naming the reason.
    - **Load, frontmatter checked** — the `SKILL.md` frontmatter is still compared with the entry,
        reads are not digest-checked, any URI under the skill root is readable, and the 16 MiB limit
        applies to the bytes actually read ([R-3](#references), Limits).
- **Recommendation:** none.

### OQ-6 — Size limits

**Resolved** by [D-17](#decisions) on 2026-12-07. The question as asked:

- **Header:** Size limits
- **Question:** What should draive do with skills above 512 files or 16 MiB: should the server
    refuse them or serve them with a warning, and should the client decline them or load them?
- **Why it matters:** Blocks FR-13 and FR-29. Servers SHOULD NOT serve such skills; hosts MUST
    support skills up to the limits and MAY support larger; a host declining one SHOULD tell the
    user why ([R-3](#references), Limits). The lazy local `Skill` does not know file sizes until
    their entry is prepared (FR-17).
- **Options:**
    - **Strict both sides** — the server answers `-32603` for such a skill and logs the reason; the
        client declines such an entry before reading a file, with `SkillUnavailable` reason
        `"declined"` and a warning.
    - **Warn on server, decline on client** — the server serves it with a warning log; the client
        declines it as above.
    - **Warn on server, load on client** — the server warns; the client loads skills of any size.
- **Recommendation:** none.

### OQ-7 — Directory reading

**Resolved** by [D-23](#decisions) on 2026-12-07. The question as asked:

- **Header:** Dir reads
- **Question:** Should the draive server declare `directoryRead: true` and answer
    `resources/directory/read`, and should the client route directory URIs of `read_skill_resource`
    to it on servers that declare it?
- **Why it matters:** Blocks FR-12 and FR-31. A manifest already lists every file of a non-dynamic
    skill ([R-3](#references)); directory reads let a model browse `templates/`-style folders, but
    "Hosts **MUST NOT** treat a live directory result as extending the retained manifest"
    ([R-2](#references)).
- **Options:**
    - **Neither side** — the server declares `{}`; the client never calls the method.
    - **Server only** — the server answers directory reads for every directory of a served skill with
        `inode/directory` children; the client does not use them.
    - **Both sides** — as server only, and the client's read tool answers a directory URI of an
        activated skill from `resources/directory/read`, filtered to held-entry files.
- **Recommendation:** none.

### OQ-8 — Disambiguating skill names

**Resolved** by [D-24](#decisions) on 2026-12-07. The question as asked:

- **Header:** Name clashes
- **Question:** When two remote skills share a name (on one server or across servers), how should
    the catalog tool show them to the model?
- **Why it matters:** Blocks FR-30. "When two entries in one listing collide on `name`, hosts
    **MUST** disambiguate them" ([R-5](#references), per WebExplorer); activation is by server and
    URI either way (FR-35). Tools of several MCP servers get a prefix only on collision (TDS-001
    D-13).
- **Options:**
    - **Prefix on collision** — only colliding names are shown as `<server>_<name>`, as for tools.
    - **Always qualified** — every skill is shown as `<server>/<name>`.
    - **Name plus identity** — names stay as written and every catalog line shows server and URI next
        to the name, which already tells colliding skills apart.
- **Recommendation:** none.

### OQ-9 — Bytes of a text file's digest

**Resolved** by [D-13](#decisions) on 2026-12-07. The question as asked:

- **Header:** Text bytes
- **Question:** Which bytes should the digest and size of a skill file served as text cover, given
    that the extension says only "raw bytes" and draive serves text in its declared charset?
- **Why it matters:** Blocks FR-7, FR-9 and FR-26. The spec defines no encoding for `text` contents
    ([R-5](#references), per WebExplorer); the conformance client hashes the text as UTF-8
    (`createHash('sha256').update(s, 'utf8')`, [R-11](#references)) and its server checks read
    `SKILL.md` only as text ([R-11](#references)). TDS-001 FR-54 serves any text media type that
    decodes in its charset as text, so a Latin-1 file would be re-encoded differently by a client.
- **Options:**
    - **UTF-8 text, else blob (Recommended)** — the server hashes the stored bytes and serves a skill
        file as `TextResourceContents` only when those bytes decode as UTF-8, otherwise as
        `BlobResourceContents`; the client hashes UTF-8 of `text` and the decoded bytes of `blob`;
        digests always match. Reason: it is what the conformance client checks ([R-11](#references)).
    - **Always blob** — every skill file is a blob and the client hashes decoded bytes; generic
        clients and the conformance server checks get no text for `SKILL.md`.
- **Recommendation:** UTF-8 text, else blob, per the conformance client ([R-11](#references)).

### OQ-10 — Skills over the tools bridge

**Resolved** by [D-26](#decisions) on 2026-12-07. The question as asked:

- **Header:** Bridge skills
- **Question:** Should the Claude Code tools bridge, which is a draive `MCPServer`, also serve
    draive skills to Claude Code over the Skills extension?
- **Why it matters:** Out of scope unless chosen. draive disables Claude Code's bundled skills
    (`src/draive/claude/launch.py:622`) and loads skills only from plugin directories
    (`src/draive/claude/config.py:707-708`, `802` at 6d88d83); Claude Code's support of the
    extension is listed as beta ([R-7](#references), per WebExplorer); executing skill content needs
    per-skill approval ([R-5](#references)).
- **Options:**
    - **Not now** — a non-goal of this specification.
    - **Serve skills** — `ClaudeCodeConfig` takes draive skills and the bridge serves them; a live
        check of Claude Code's support comes first.
- **Recommendation:** none.

### OQ-11 — Skill files in `resources/list`

**Resolved** by [D-18](#decisions) on 2026-12-07. The question as asked:

- **Header:** Listed files
- **Question:** Should a draive server list every skill file in `resources/list`, only `SKILL.md`,
    or none of them (readable through `resources/read` only)?
- **Why it matters:** Blocks FR-9. No source requires either ([R-5](#references), per WebExplorer);
    the conformance server checks look for `SKILL.md` in `resources/list` first and fall back to
    `skills/list` ([R-11](#references)); TDS-001 FR-53 lists every `Resource` of a server.
- **Options:**
    - **Every file** — skill files are ordinary resources in `resources/list`, sorted with the others;
        generic clients see them.
    - **Only `SKILL.md`** — one listed resource per skill; supporting files are readable but not
        listed.
    - **None** — skill files are readable only; `resources/list` shows the server's own resources.
- **Recommendation:** none; the conformance check looks for `SKILL.md` in `resources/list`
    ([R-11](#references)), which argues only against "None".

### OQ-12 — Skills without a `SKILL.md` file

**Resolved** by [D-15](#decisions) on 2026-12-07. The question as asked:

- **Header:** Skill.of
- **Question:** Under the lazy `Skill`, which has to hold a `SKILL.md`, what should `Skill.of` (an
    in-memory skill built in code) take?
- **Why it matters:** Blocks FR-50. `Skill.of` builds a skill from name, description, instructions
    and resources without a `SKILL.md` today (`src/draive/skills/types.py:180-217`); FR-37 requires
    one and FR-49 derives the instructions from it, so the file is the one owner of the body.
- **Options:**
    - **Synthesize** — `Skill.of(name, *, description, instructions, files={...}, meta=None)` renders
        `SKILL.md` from name, description and instructions with the Agent Skills checks, and refuses a
        `SKILL.md` key in `files`.
    - **File required** — `Skill.of(files={...}, meta=None)` takes the files, `SKILL.md` included, and
        reads name and description from its frontmatter.
- **Recommendation:** none.

### OQ-13 — Skills methods from clients not declaring the extension

**Resolved** by [D-14](#decisions) on 2026-12-07. The question as asked:

- **Header:** Undeclared
- **Question:** How should a draive server answer `skills/list` and `skills/get` from a client whose
    request does not declare the Skills extension?
- **Why it matters:** Blocks FR-11. The skills spec documents no fallback; the base protocol lets
    the supporting side "either revert to core protocol behavior or reject the request with an
    appropriate error" ([R-12](#references), per WebExplorer); the Python SDK server appears not to
    check (per WebExplorer, inferred). Skill files stay readable either way (FR-9).
- **Options:**
    - **Core fallback** — `unsupported="core"`: the methods are unknown to such a client, `-32601`
        (TDS-001 FR-5, FR-87).
    - **Reject** — `unsupported="reject"`: `-32021` naming the missing extension (TDS-001 FR-14).
    - **Answer anyway** — the methods answer every client; needs a third `unsupported` value in
        TDS-001 FR-87, against D-11 (only `skills` changes TDS-001).
- **Recommendation:** none.

### OQ-14 — Refresh after a verification failure

**Resolved** by [D-20](#decisions) on 2026-12-07. The question as asked:

- **Header:** Refresh
- **Question:** After a remote skill fails verification (digest, size, frontmatter or unlisted
    file), should the client refresh its entry with an uncached `skills/get` and retry once, or
    fail?
- **Why it matters:** Blocks FR-45. The host "rejects content and refreshes the entry"
    ([R-2](#references)); a refresh has to bypass the cache of FR-24, and a refreshed entry is a new
    `Skill` (FR-46) that the model has not activated.
- **Options:**
    - **No refresh** — the failure is reported; the next `read_skill` or `skill(uri)` gets a fresh
        entry once the cache expires.
    - **Refresh, no retry** — the failure is reported and the cached entry for that URI is dropped, so
        the next `read_skill` fetches it again.
    - **Refresh and retry once** — one uncached `skills/get`, then one retry of the read against the
        new entry; a second failure is reported.
- **Recommendation:** none.

### OQ-15 — When the server prepares entries

**Resolved** by [D-12](#decisions) on 2026-12-07. The question as asked:

- **Header:** Entry prep
- **Question:** When should a draive server read a skill's files to compute its entry (digests and
    sizes): on every `skills/list` and `skills/get`, once per server lifespan on first use, or when
    the server lifespan is entered?
- **Why it matters:** Blocks FR-17, and with it FR-4, FR-5 and FR-16. Files are read lazily (D-9),
    clients refetch on every listing (`ttlMs` `0`, D-3), and a skill up to 16 MiB is hashed per
    preparation.
- **Options:**
    - **Per request** — always fresh; every listing reads every file of every skill; a failing skill
        fails the request with `-32603`.
    - **Once per lifespan, lazily** — prepared on first use and kept until the lifespan exits; files
        changed later are served with stale digests, so clients fail verification; a failing skill
        fails each request needing it.
    - **On entering the lifespan** — prepared with the disposables (a change to TDS-001 FR-131,
        against D-11); an invalid skill fails the lifespan entering; same staleness as above.
- **Recommendation:** none.

### OQ-16 — Bound of the catalog description

**Resolved** by [D-21](#decisions) on 2026-12-07. The question as asked:

- **Header:** Catalog cap
- **Question:** The `read_skill` description lists every remote skill and grows with the catalog;
    should draive bound it, and what happens beyond the bound?
- **Why it matters:** Blocks FR-35. The caller asked for the growth of the description to be
    addressed with the answer to OQ-3. Each line holds a name (up to 64 characters), a description
    (up to 1024 characters), a server and a URI ([R-8](#references)); no provider limit on tool
    description length is cited in this document.
- **Options:**
    - **No bound** — every skill is listed in full.
    - **Truncate descriptions** — each skill's description is cut to 200 characters by default, set by
        a `tools(description_limit=...)` parameter; every skill stays listed.
    - **Cap the count** — at most 100 skills by default, set by a `tools(skills_limit=...)` parameter,
        are listed, and the description says that more exist and can be loaded by URI (FR-43).
- **Recommendation:** none.

### OQ-17 — Computing digests of large files

**Resolved** by [D-22](#decisions) on 2026-12-07. The question as asked:

- **Header:** Hashing
- **Question:** How should draive compute SHA-256 of skill files up to 16 MiB without blocking the
    event loop, given the rule to avoid custom threading?
- **Why it matters:** Blocks NFR-2. Both sides hash every file they serve or verify (FR-7, FR-26);
    `AGENTS.md` forbids long synchronous operations on the loop and asks to avoid custom threading.
- **Options:**
    - **On the loop** — hash inline; one 16 MiB file blocks the loop for the duration of one hash.
    - **In a worker thread** — `asyncio.to_thread` for every file, an exception to "avoid custom
        threading".
    - **Chunked on the loop** — hash in chunks of a fixed size, yielding to the loop between chunks.
- **Recommendation:** none.

### OQ-18 — Caching verified files

**Resolved** by [D-25](#decisions) on 2026-12-07. The question as asked:

- **Header:** File cache
- **Question:** Should `MCPSkillsClient` keep the verified bytes of files it read, by URI and
    digest, for the entering, so a later read of an unchanged file sends no request?
- **Why it matters:** Not blocking any requirement as written; adding it changes FR-25's request
    count and memory use (up to 16 MiB per activated skill). Hosts "SHOULD cache what they do
    retrieve" ([R-5](#references), per WebExplorer) and "SHOULD cache verified skill content
    locally, populated on demand as files are read rather than in bulk", and a cached file "whose
    digest matches the current entry can be served without fetching it again" ([R-3](#references)).
- **Options:**
    - **No cache** — every read sends `resources/read`.
    - **Cache per entering** — verified bytes kept by URI and digest until the client enters again.
- **Recommendation:** none.

### OQ-19 — Lazy instructions in `Agent.generative`

**Resolved** by [D-16](#decisions) on 2026-12-07. The question as asked:

- **Header:** Lazy agent
- **Question:** For `Agent.from_skill` to read `SKILL.md` per turn, should `Agent.generative` accept
    an async instructions provider publicly, or should `from_skill` build its own step privately?
- **Why it matters:** Blocks the implementation shape of FR-38, not its behavior. `Agent.generative`
    takes `Template | ModelInstructions` and resolves it per step
    (`src/draive/agents/agent.py:226-231`).
- **Options:**
    - **Public provider** — `instructions` also takes `Callable[[], Awaitable[ModelInstructions]]`,
        awaited at each turn; a public API addition with documentation.
    - **Private step** — `from_skill` composes its step from private helpers shared with `generative`;
        no public change.
- **Recommendation:** none.

### OQ-20 — Read limit of dynamic skills outside the skills tools

**Resolved** by [D-49](#decisions) on 2026-12-14. The question as asked (round 5):

- **Header:** Dynamic cap
- **Question:** A remote skill can be marked "dynamic": its files carry no checksums, so draive caps
    what it reads from such a skill at 16 MiB. The review of 2026-12-14 moved that counter out of
    the skill object into the skills tools, where it counts per activation (from the model loading
    the skill with `read_skill` until it loads it again). Code that uses such a skill directly, for
    example an agent built with `Agent.from_skill` that reads the skill's files through its resource
    tool, now reads without any cap. Should draive cap those reads too?
- **Why it matters:** Decides the reach of FR-67 and the "Lim" cell of the dynamic entries row of
    [Coverage](#coverage). The extension asks a host loading a dynamic skill to apply the total-size
    limit to what it retrieves ([R-3](#references), Skill entries, Limits); this document calls the
    skills tools the host (Glossary), and D-45 keeps the `Skill` free of a counter, so a read
    through `Skill.resource` is uncounted under either option.
- **Options:**
    - **Only the skills tools** — reads through the skills tools are capped at 16 MiB per activation;
        reads through `Skill.resource` and `Skill.resources_tool()` are not, and the documentation
        (FR-41) tells applications that present dynamic skills themselves to apply their own limit. No
        further work; an agent built from a dynamic skill can read without a bound.
    - **Resource tool counts too** — each tool that `Skill.resources_tool()` returns (and so each
        agent of `Agent.from_skill`) counts the bytes it reads from a dynamic skill and fails reads
        past 16 MiB for as long as that tool exists; `Skill.resource` called directly stays uncapped.
        A small addition with its own requirement and test; the cap then lasts for the tool's
        lifetime, not per activation, since such an agent never loads the skill again.
- **Recommendation:** none; whether an agent built from one skill acts as a host under the extension
    is not settled by the cited text.
- **Blocks:** nothing; FR-67 holds under both options, and the answer adds or does not add a
    requirement on `Skill.resources_tool()`.

### OQ-21 — Skills of Claude Code runs while Claude Code ignores them

**Resolved** by [D-64](#decisions) on 2026-12-16. The question as asked (round 10):

- **Header:** CC skills
- **Question:** draive can hand its own skills to Claude Code: `ClaudeCodeConfig.skills` makes the
    local tools server of a run (the bridge) offer them over MCP. The live check that this document
    requires before the feature ships was run on Claude Code 2.1.348 and failed: Claude Code never
    asked the bridge for skills, so the model never saw them. Should the field ship anyway, or be
    removed until a Claude Code version passes the check?
- **Why it matters:** FR-61 says the skills of FR-58 ship only after the live check passes; it
    failed on 2.1.348 ([R-14](#references), D-58). Changes FR-58, FR-59 (its skills part), FR-60,
    FR-61, FR-41 (the Claude Code guide) and the Claude Code rows of
    [Compatibility and migration](#compatibility-and-migration); the code of this part is commit
    e365739, with the bridge fix a682ef1.
- **Options:**
    - **Keep, documented as unused** — the field and the bridge's serving of skills stay; the guide
        says that Claude Code 2.1.348 does not use them yet; FR-61 changes from a gate on shipping to
        a check re-run on each Claude Code update. Harmless at run time: the bridge serves, Claude
        Code ignores. Skills start working without a draive change once Claude Code declares the
        extension, but a user who sets the field today gets no effect and no error, and the code and
        its tests (preparation in the bridge, D-61) stay to be maintained.
    - **Remove until it passes** — `ClaudeCodeConfig.skills` and the bridge's serving of skills are
        removed (the code of e365739 reverted; `MCPServer(skills=...)` and `MCPSkillsClient` stay);
        FR-58 to FR-60 are withdrawn or marked deferred. Nobody can configure a feature that does
        nothing; re-adding it later means restoring that commit and running FR-61 again.
- **Recommendation:** none; it is a trade-off between offering a feature that is inert today and
    removing working code that will be needed again.
- **Blocks:** shipping FR-58 to FR-60 and the matching part of FR-41; nothing else.

### OQ-22 — YAML aliases in skill frontmatter

**Resolved** by [D-65](#decisions) on 2026-12-16. The question as asked (round 10):

- **Header:** YAML alias
- **Question:** A skill's `SKILL.md` starts with YAML frontmatter, which draive converts to JSON
    values to compare it with the skill's entry. YAML lets one value repeat another by reference
    (anchors and aliases); nested references expand exponentially when converted, so a remote server
    can send a `SKILL.md` of a few hundred bytes that stalls the application for seconds to minutes
    and takes gigabytes of memory. Should draive refuse aliases in frontmatter, bound the converted
    size, or accept the risk?
- **Why it matters:** A probe at e365739 (reported by the review, not re-run here) measured a
    366-byte `SKILL.md` stalling the event loop 1.33 s at 244 MB of memory, 416 bytes 12.1 s at 1.68
    GB, about ten times more per further 50 bytes. The conversion is `frontmatter_values`
    (`src/draive/mcp/skills/types.py:182-200` at a682ef1), reached on the client through
    `read_skill`, `Skill.instructions()` and `Skill.resource("SKILL.md")` of a remote skill (FR-27;
    `src/draive/mcp/skills/client.py:745-762` at a682ef1), and on the server when it is entered, for
    its own skills (FR-10, FR-17; `src/draive/mcp/skills/server.py:305-321` at a682ef1). The Agent
    Skills format defines `name`, `description`, `license`, `compatibility` and `allowed-tools` as
    strings and `metadata` as a map of strings to strings, and neither it nor SEP-2640, which
    delegates the format to it, mentions anchors, aliases or a YAML subset ([R-8](#references),
    [R-3](#references), per WebExplorer, 2026-12-16). Changes FR-10, FR-27 and
    [Frontmatter values](#frontmatter-values).
- **Options:**
    - **Refuse aliases (Recommended)** — frontmatter holding an anchor or an alias has no JSON value:
        on the client a frontmatter verification failure (FR-27, refreshed per FR-45), on the server a
        configuration error that fails its entering (FR-17). Closes the attack for every size; a skill
        whose frontmatter uses aliases, legal YAML but unused by any field the format defines, stops
        loading.
    - **Bound the converted size** — the conversion stops at a node or byte budget (a new constant,
        for example relative to the size of `SKILL.md`) and exceeding it is a frontmatter failure as
        above. Aliases within the budget keep working; the budget is a new observable limit whose
        value has to be chosen, and work up to it is still spent on the event loop.
    - **Accept** — no change; a remote server can stall the application and exhaust its memory through
        one `SKILL.md`, recorded as a known risk.
- **Recommendation:** Refuse aliases: no field the Agent Skills format defines needs them, and
    neither it nor SEP-2640 mentions them ([R-8](#references), [R-3](#references), per WebExplorer).
- **Blocks:** a change to FR-10, FR-27, [Frontmatter values](#frontmatter-values) and
    `frontmatter_values`, with tests; nothing else.

### OQ-23 — Overall deadline of paged skills listings

**Resolved** by [D-66](#decisions) on 2026-12-16. The question as asked (round 10):

- **Header:** Paging
- **Question:** When draive reads a remote server's skills or a skill directory, it follows the
    server's "next page" cursors until the server sends none or repeats one. A server that sends a
    fresh cursor on every page keeps draive paging forever, with growing memory, and since the
    skills tools ask servers one after another, one such server blocks the skills tools of every
    server. The core MCP listings already end such paging with one deadline. Should the skills
    listings get the same deadline, a page cap, or neither?
- **Why it matters:** FR-23 and FR-64 stop only on a missing or repeated cursor
    (`src/draive/mcp/skills/client.py:318-346`, `503-543` at a682ef1); a probe with a 0.5 s request
    timeout was still paging after 4.0 s and 3,033 requests (reported by the review, not re-run
    here). The catalog awaits the clients one after another (`client.py:984-997` at a682ef1), so
    `MCPSkillsClient.skills()`, the tools provider's `load()`, `search_skills` and directory reads
    all hang. TDS-001 FR-19 (D-103) bounds `tools/list` and `resources/list` by one deadline of
    `request_timeout` over all pages, raising `MCPTimeout` (`_listing_deadline`,
    `src/draive/mcp/client.py:1720-1738` at a682ef1). Changes FR-23, FR-64 and FR-65.
- **Options:**
    - **The core's deadline (Recommended)** — both loops get TDS-001 FR-19's deadline: all pages of
        one listing or directory read together take at most the client's `request_timeout`, else
        `MCPTimeout` with the method. Needs `_listing_deadline` moved from `client.py` into the
        private extension seam (`src/draive/mcp/extensions.py`) and the client's `request_timeout`
        read through it, with the core's behavior unchanged. A timed-out listing is skipped by the
        tools with a warning (FR-65) and a timed-out directory read fails visibly (FR-34, FR-36).
        Bounds time, not memory, as in the core.
    - **A page cap** — a listing or directory read stops with an error after a fixed number of pages
        (a new constant and a new observable limit, unlike the core); a slow server answering few
        pages is not bounded in time by it.
    - **Accept** — no change; one hostile server can hang every server's skills tools, recorded as a
        known risk.
- **Recommendation:** The core's deadline: the threat is the one TDS-001 D-103 answered for core
    listings, and one rule then bounds every paged listing of the client.
- **Blocks:** a change to FR-23, FR-64 and the private seam, with tests; nothing else.

### OQ-24 — Validation of remote skill names, descriptions and URIs

**Resolved** by [D-67](#decisions) on 2026-12-16. The question as asked (round 10):

- **Header:** Entry check
- **Question:** The skills tools show the model a catalog with one line per remote skill: its name,
    description, server and URI, taken from what the server sent. Draive checks only that name and
    description are strings, so a server can put line breaks into a name or URI to forge catalog
    lines that look like another server's skills, or send a 200,000-character description that rides
    in a tool description on every model request. Should draive reject such entries, clean them up
    only when rendering the catalog, or accept them?
- **Why it matters:** FR-52 requires only a string `name` and `description`; the catalog line is
    `- {name}: {description} (server ..., URI ...)` with only the description's whitespace collapsed
    (`src/draive/mcp/skills/client.py:849-851` at a682ef1). Routing and verification still use the
    real server, so a forged line cannot read another server's skill, but the model is misled about
    which server offers what (FR-33). Local skills already get the Agent Skills name rule (1 to 64
    lower-case letters, digits and single hyphens) and description rule (1 to 1024 characters)
    (`src/draive/skills/types.py:751-769` at a682ef1), and SEP-2640 delegates the skill format to
    Agent Skills ([R-3](#references), [R-8](#references), per WebExplorer, 2026-12-16). Changes
    FR-52, and FR-35 and FR-56 for the second option.
- **Options:**
    - **Validate entries** — FR-52 also applies the Agent Skills name and description rules, as local
        skills do, and refuses control characters in URIs; such entries are skipped with a warning and
        `skill(uri)` raises `SkillUnavailable` reason `"invalid"`. A conforming server loses nothing;
        skills of a server with non-conforming names (for example upper-case) become unusable through
        draive, which is stricter than D-17's choice to load oversized skills.
    - **Sanitize when rendering** — entries load as sent; the catalog and `search_skills` lines escape
        line breaks and control characters and cut descriptions to a fixed length (a new constant to
        choose). Lenient towards servers, but the model sees altered names, and `Skill.name` and
        `Skill.description` of a remote skill still hold the raw values for other uses.
    - **Accept** — no change; recorded as a known risk of trusting servers' entries.
- **Recommendation:** none; the facts favor neither strictness nor leniency towards non-conforming
    servers.
- **Blocks:** a change to FR-52 (or FR-35 and FR-56), with tests; nothing else.

### OQ-25 — Sharing one skills tools provider

**Resolved** by [D-68](#decisions) on 2026-12-16. The question as asked (round 10):

- **Header:** Sharing
- **Question:** The skills tools remember which skills the model has activated, and, for skills
    without checksums, how many bytes were read (capped at 16 MiB); this memory belongs to the tools
    provider object and lasts as long as it. If one provider is shared by several concurrent
    conversations or agents, they share activations and that read budget. Is a provider meant to be
    created per conversation or agent (to be documented), or must it keep conversations apart (a
    design change)?
- **Why it matters:** FR-62, FR-67 and D-33 tie the activation registry and the read counts to the
    provider instance returned by each `MCPSkillsClient.tools(...)` call. A provider's loader
    receives only loader-specific `**extra` arguments (`src/draive/tools/types.py:179-186` at
    a682ef1), no identity of a conversation. Changes FR-41, or FR-62 and FR-67.
- **Options:**
    - **Per agent, documented (Recommended)** — no code change; FR-41 has the guide state that a
        provider is created per conversation or agent and that a shared provider shares activations
        and the 16 MiB budget of dynamic skills. A shared provider stays possible and its effect is
        stated.
    - **Isolate conversations** — the registry is kept per conversation, which needs a way to tell
        conversations apart that the provider does not receive today (for example a registry per
        haiway scope); a new design, its interface and tests, and FR-62's persistence across `load()`
        calls is redefined.
- **Recommendation:** Per agent, documented: D-33 already ties the registry to one provider
    instance, and the provider receives no conversation identity to key a registry by.
- **Blocks:** a sentence in FR-41 and the guide, or a redesign of FR-62 and FR-67.

### OQ-26 — Control characters in a server's own descriptions

**Resolved** by [D-78](#decisions) on 2026-12-16. The question as asked (round 12):

- **Header:** Descriptions
- **Question:** draive clients now skip a remote skill whose description holds a control character
    other than whitespace (an escape sequence, for example). A draive server still serves its own
    skills with such descriptions, while it already refuses skill file names its clients would
    refuse. Should the server refuse such a skill too?
- **Why it matters:** D-73 makes `MCPServer` refuse a skill whose file URI every draive client would
    refuse (FR-15); the description rule of D-72 has no such counterpart: the server checks names
    and descriptions only by the Agent Skills rules of `ParsedFrontmatter`
    (`src/draive/skills/types.py:827-829` at fae116f), so it can publish an entry its draive clients
    skip with a warning (FR-52). Changes FR-15 or nothing.
- **Options:**
    - **Refuse at construction** — `MCPServer(skills=...)` raises `ValueError` for a skill whose
        description holds such a character, as for file paths (D-73); a configuration error shows when
        the server is built, and such a skill can no longer be served at all.
    - **Leave as is** — the server serves it; draive clients skip it with a warning, and other clients
        receive the description unchanged; no code change.
- **Recommendation:** none: refusing matches D-73, while leaving it keeps the server's rules equal
    to those of local skills; which matters more is the user's call.
- **Blocks:** nothing; a requirement in FR-15 when answered "Refuse at construction".

## Unverified

- Statements attributed to [R-1](#references), [R-2](#references), [R-4](#references) to
    [R-9](#references), [R-11](#references) and [R-12](#references) are per WebExplorer. The quotes
    of [R-5](#references) came from a summarizing fetch in short fragments; its full prose was not
    retrieved, so differences from the Final SEP ([R-3](#references)) after finalization are not
    known here. [R-3](#references) was read here from the fetched raw page.
- The schema of [R-4](#references) was reassembled by WebExplorer from several fetch passes and not
    byte-checked; the commit `c040fe2` of `ext-skills` main (2026-11-29) is per WebExplorer.
- The conformance facts ([R-11](#references)) were read from the `main` branch, not a pinned commit.
- FR-52's rules that `uri` ends in `/SKILL.md` and that file URIs lie under the skill root follow
    the `skill://` layout of [R-3](#references); for other schemes they are derived (A-2).
- Python SDK behavior (no client-capability check on the server, no digest check found on the
    client) is inferred by WebExplorer from the absence of matches in a few files.
- Code facts marked "per CodeExplorer" were not re-opened.
- Claude Code's support of the extension (A-4) and whether `--disable-slash-commands` hides skills
    the bridge serves (A-5) rest on two live runs reported to this document, not repeated here: the
    probe of Claude Code 2.1.346 on 2026-12-14 ([R-13](#references)), which saw no declaration of
    the extension and no `skills/list`, and the live check of FR-61 on Claude Code 2.1.348 on
    2026-12-16 ([R-14](#references), below). A-4 fails on both versions; A-5 holds on 2.1.348 only
    in that the flag hides nothing when Claude Code never asks for the bridge's skills, and is not
    yet observable on a version that uses them.
- What `--disable-slash-commands` turns off besides slash commands, and so what a run without it
    exposes beyond the bridge's skills, is not verified against Claude Code's documentation; plugin
    runs already run without it (`src/draive/claude/launch.py:871-880` at 6d88d83).
- [R-12](#references)'s fallback sentence, the
    `ReadResourceDirectoryResult extends PaginatedResult, CacheableResult` declaration of
    [R-4](#references) (`ttlMs` and `cacheScope` required, `resultType` from `Result`), the R-5
    sentence "Hosts SHOULD cache what they do retrieve" and the conformance file list are per
    WebExplorer (2026-12-07), from summarizing fetches, not byte-checked. FR-8 already sets the
    cache fields on directory results.
- A-6 rests on a local probe with a `Configuration` holding a `Sequence` of a `State` with a
    callable field, standing in for `Skill`; it is to be confirmed on `ClaudeCodeConfig` itself
    (FR-58).
- That a `Skill` compares its loader by identity (D-45,
    [Compatibility and migration](#compatibility-and-migration)) is taken from the triage decision:
    haiway's `State` is a native struct
    (`.venv/lib/python3.15/site-packages/haiway/attributes/state.py:1027`) whose equality code was
    not read here; a Python function or bound method compares equal only to itself.
- FR-61 live check: run on 2026-12-16 by an Experimenter for the SubtaskManager, with the user's
    authorization, reported to this document and not repeated here ([R-14](#references)). Result:
    **fails** on Claude Code 2.1.348 (D-58).
    - Setup: draive at e365739 (phase-4 code: 7ebe734 server, 4d44913 client, 0f05f0c tools, e365739
        Claude Code skills; the bridge fix a682ef1 came later); macOS; the local Claude Code login;
        `--model haiku` (resolved `claude-haiku-5-5`);
        `ClaudeCodeConfig(skills=[Skill.of("color-codes", ...)])` whose skill holds the file
        `refs/codes.md` with the text `teal = ZX-4417`; no draive tools.
    - Launch arguments: `-p --input-format stream-json --output-format stream-json`
        `--setting-sources '' --await-initialize`
        `--initialize-fields=settings,disallowedTools,additionalDirectories --strict-mcp-config`
        `--no-chrome --permission-prompt-tool stdio --model haiku --tools ''`
        `--disable-slash-commands --no-session-persistence --max-turns 8 --max-budget-usd 0.5`;
        environment pins `MCP_SDK_GENERATION=v2`, `MCP_PROTOCOL_NEGOTIATION=auto`,
        `NO_PROXY`/`no_proxy` `127.0.0.1,localhost`, and `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS` set.
    - Variants, one run each: (i) draive's arguments, the flag present; (ii)
        `--disable-slash-commands` removed by patching the launch arguments in the probe script; (iii)
        as (ii) plus `--tools Skill`.
    - Outcome in all three: exactly two requests reached the bridge, `server/discover` and
        `resources/list` (answered with an empty list); Claude Code declared only the client extension
        `{"io.modelcontextprotocol/tasks": {}}`, although the bridge's discover result advertised
        `io.modelcontextprotocol/skills` with `directoryRead: true`; no `skills/list` and no
        `resources/read`; the model answered "#008080" without tool use, never the skill's fact. The
        init message showed the `draive` MCP server connected, and `skills` `[]` with the flag and
        `["design", "doctor"]` without it, Claude Code's own skills and not the bridge's.
- The conformance check of [R-11](#references) expects skill files in `resources/list`; FR-9 leaves
    them out (D-18), so that check reports a failure against a draive server (C-8).
- The line-break behavior of D-56 (FR-49 acceptance 3, FR-50 acceptance 4) is read from the code and
    tests at e006f4a (`src/draive/skills/types.py:806-853`, `tests/test_skills_lazy.py:422-466`);
    the tests were not run here.
- The probe measurements of OQ-22 (alias expansion: 366 bytes, 1.33 s, 244 MB; 416 bytes, 12.1 s,
    1.68 GB) and of OQ-23 (still paging after 4.0 s and 3,033 requests with a 0.5 s request timeout)
    were run at e365739 by the review and reported to this document; they were not repeated here.
- The Agent Skills field types and the absence of any mention of YAML anchors, aliases or a YAML
    subset in [R-8](#references) and [R-3](#references) (OQ-22, OQ-24) are per WebExplorer
    (2026-12-16), from summarizing fetches, not byte-checked.
- The behavior of a682ef1 cited in D-59 to D-62, FR-15, FR-17 and FR-59 was read from the code; the
    tests named there were not run here.
- The code of 2cb0a1a cited in D-69, [Frontmatter values](#frontmatter-values), FR-23, FR-52 and
    FR-64 was read with `git show`; the requirements D-64 to D-68 changed describe behavior still
    being built, so no test of it was run here. The 1 s bounds of FR-10 and FR-27 for the anchored
    lists of 9^9 strings rest on the probe of OQ-22 (416 bytes took 12.1 s at e365739), not on a run
    of the refusing code.
- The control characters of FR-52 (C0, DEL, C1) are the main agent's application of D-67, and the
    characters no skill URI holds and the control characters of a description (FR-52, FR-70) the
    SubtaskManager's application of D-71 (D-72); no source of this document defines which characters
    a URI of the extension can hold.
- No run of FR-61 after 2.1.348 is recorded yet; D-74 limits the re-runs to the Claude Code versions
    draive moves to or is tested against.
- The code and tests of fae116f cited for D-70 to D-75, FR-10, FR-15, FR-27, FR-52 and FR-70 were
    read with `git show`; the tests were not run for this document. The parse rate of 2.2 s per MB
    behind D-70 (9.4 s for 4.3 MB) was measured by the security re-check and reported to this
    document, not repeated here. The Unicode categories of FR-52 are those of the `unicodedata` of
    the running Python; the listed code points are those of Unicode 15.0 as read here with Python's
    `unicodedata`, not with the project's Python 3.15.
- That the haiway citations hold at haiway 0.73.1 (D-57) rests on the brief's `diff -rq` of the
    0.73.0 and 0.73.1 installs, not repeated here, as 0.73.0 is no longer installed.
- The code and tests of 7351572 cited for D-77, D-78, C-10, C-11, FR-10, FR-15, FR-27 and FR-35 were
    read with `git show`; the tests were not run for this document. The measurements behind D-77,
    C-10 and C-11 were taken by the writer of 7351572 on CPython 3.15.1 with PyYAML 6.0.4 and
    reported in the brief, not repeated here: the frontmatter of flow lists nested 300 deep at the
    byte cap took 3.25 s and was accepted at fae116f, and is refused in 0.040 s at 7351572; the
    slowest frontmatter accepted, flow lists nesting exactly 8 nodes, parses in 0.40 s; a flat
    frontmatter at the cap parses in 0.22 s; a 16 MiB `SKILL.md` of tiny lines went from a peak of
    515 MB and 0.76 s to about 48 MB and 0.025 s. That `RecursionError` is no longer reachable where
    frontmatter becomes JSON values is per the brief; the code read here checks the depth before
    each node is composed (`src/draive/skills/types.py:976-992` at 7351572), and no run proves it.
- Commits e3debf3 (every PyYAML failure of a frontmatter translated into `ValueError`) and 7e93b3f
    ("Refuse frontmatter integers too long for a decimal string") lie between fae116f and 7351572
    and are not recorded by any requirement: the integer row of
    [Frontmatter values](#frontmatter-values) does not state the second one (D-79).
- The costs D-82 records are the question's, from the main agent's investigation of 2026-12-18, not
    re-measured here: about 0.4 ms per read of a normal `SKILL.md` and about 1 to 1.5 s per read of
    a worst-case one at the frontmatter cap; C-10's 0.8 s per call rests on the measurement of
    7351572 above. The two were taken on different runs and are not reconciled here.

## Traceability

Each requirement with its source, the number of its acceptance criteria and what it depends on. D-1
to D-7 trace to the brief, D-8 to D-26 to the user's answers of 2026-12-07, D-27 to D-36 to the main
agent, D-37 to D-40 to the user's decisions of 2026-12-14, D-41 to D-43 to the SubtaskManager's
decisions delegated by the user or taken within D-37, D-44 to D-48 to the main agent's review triage
of 2026-12-14, D-49 to the user's answer of 2026-12-14, D-50 to the main agent's review triage of
2026-12-14, D-51 to D-55 to the main agent's briefs of 2026-12-14, D-56 to the user's answer of
2026-12-15 to Q-10, D-57, D-58, D-63 and D-69 to the main agent's briefs of 2026-12-16, D-59 to D-62
to the SubtaskManager's decisions of 2026-12-16, and D-64 to D-68 to the user's answers of
2026-12-16 to OQ-21 to OQ-25, D-70, D-71 and D-74 to the user's answers of 2026-12-16 after the
security re-check, D-72, D-73 and D-75 to the SubtaskManager's decisions of 2026-12-16 within or
derived from them, D-76 to the main agent's brief of 2026-12-16, D-77 and D-78 to the user's answers
of 2026-12-16 on parse cost and to OQ-26, D-77 applied by the SubtaskManager, D-79 to the main
agent's brief of 2026-12-16, and D-80 and D-81 to the main agent's MCP refactoring round of
2026-12-18, and D-82 and D-83 to the user's decisions of 2026-12-18 on the parse of a remote
`SKILL.md` and on escaping the URIs the model gives.

| ID                                                           | Title                                       | Source                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Acceptance criteria | Depends on                                    |
| ------------------------------------------------------------ | ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | --------------------------------------------- |
| [FR-1](#fr-1--server-declaration)                            | Server declaration                          | D-8; D-11; [R-2](#references), Capabilities.                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 2                   | FR-12                                         |
| [FR-2](#fr-2--resources-capability-with-skills)              | `resources` capability with skills          | [R-3](#references), Capabilities; D-11.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | —                                             |
| [FR-3](#fr-3--skill-uris)                                    | Skill URIs                                  | [R-3](#references), Skill URIs; derived from `Skill` having no path prefix (`src/draive/skills/types.py:304-308`).                                                                                                                                                                                                                                                                                                                                                                                                    | 1                   | —                                             |
| [FR-4](#fr-4--skillslist-on-the-server)                      | `skills/list` on the server                 | [R-4](#references) (`ListSkillsResult`); TDS-001 FR-18, FR-48; D-2.                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 2                   | FR-6, FR-8, FR-11, FR-17                      |
| [FR-5](#fr-5--skillsget-on-the-server)                       | `skills/get` on the server                  | [R-2](#references), errors table; [R-4](#references) (`GetSkillResult`).                                                                                                                                                                                                                                                                                                                                                                                                                                              | 2                   | FR-6, FR-8, FR-11, FR-17                      |
| [FR-6](#fr-6--manifest-of-a-served-skill)                    | Manifest of a served skill                  | [R-2](#references), Listing; derived ordering for reproducible results.                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | FR-3, FR-7                                    |
| [FR-7](#fr-7--digests-and-sizes-on-the-server)               | Digests and sizes on the server             | [R-3](#references), Integrity and verification; [R-4](#references), `SkillResource`; D-13.                                                                                                                                                                                                                                                                                                                                                                                                                            | 1                   | FR-17                                         |
| [FR-8](#fr-8--cache-fields-of-skills-results)                | Cache fields of skills results              | [R-2](#references); D-3 (TDS-001 D-15).                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | —                                             |
| [FR-9](#fr-9--skill-files-through-resourcesread)             | Skill files through `resources/read`        | [R-3](#references), Reading, Backward compatibility; [R-5](#references); D-11; D-13; D-18.                                                                                                                                                                                                                                                                                                                                                                                                                            | 5                   | FR-17                                         |
| [FR-10](#fr-10--frontmatter-of-a-served-skill)               | Frontmatter of a served skill               | [R-4](#references), `Skill.frontmatter`; [R-3](#references), Integrity and verification; D-30; D-65; D-70; D-75; D-77; `src/draive/skills/types.py:889-893` and `src/draive/mcp/skills/server.py:315-330` at fae116f; `src/draive/skills/types.py:866-906`, `911-949`, `956-992`, `src/draive/mcp/skills/server.py:320-334` and `tests/test_mcp_skills_server.py:515-571` at 7351572.                                                                                                                                 | 13                  | FR-17                                         |
| [FR-11](#fr-11--clients-not-declaring-the-extension)         | Clients not declaring the extension         | D-14; TDS-001 FR-5, FR-87.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 2                   | —                                             |
| [FR-12](#fr-12--directory-reads-on-the-server)               | Directory reads on the server               | D-23; [R-3](#references), Directory listing; [R-2](#references), Directories; TDS-001 FR-18.                                                                                                                                                                                                                                                                                                                                                                                                                          | 3                   | FR-8, FR-17                                   |
| [FR-13](#fr-13--size-limits-of-served-skills)                | Size limits of served skills                | D-17; [R-3](#references), Limits.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 1                   | FR-17                                         |
| [FR-14](#fr-14--dynamic-skills-not-served)                   | Dynamic skills not served                   | derived from FR-6 and FR-37: the listing of a `Skill` is fixed at construction.                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                                             |
| [FR-15](#fr-15--skill-configuration-errors)                  | Skill configuration errors                  | derived from FR-3 and TDS-001 FR-53; D-59; D-60; D-73; D-78; `src/draive/mcp/skills/server.py:53-75`, `269-278` and `src/draive/mcp/server.py:219-222`, `709-710` at a682ef1; `src/draive/mcp/skills/server.py:85-89` at fae116f; `src/draive/mcp/skills/server.py:75-76`, `src/draive/mcp/skills/types.py:245-255` and `tests/test_mcp_skills_server.py:799-823` at 7351572.                                                                                                                                         | 7                   | —                                             |
| [FR-16](#fr-16--failures-while-serving-skills)               | Failures while serving skills               | [R-2](#references), errors table; TDS-001 FR-72, FR-147.                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 1                   | —                                             |
| [FR-17](#fr-17--entry-preparation)                           | Entry preparation                           | D-12; D-37; D-61; D-62; TDS-001 FR-131; `.venv/lib/python3.15/site-packages/haiway/context/disposables.py:107-171`; `src/draive/mcp/skills/server.py:78-99` at a682ef1.                                                                                                                                                                                                                                                                                                                                               | 5                   | TDS-001 FR-131, TDS-001 FR-129                |
| [FR-20](#fr-20--client-declaration)                          | Client declaration                          | D-8; D-43; TDS-001 FR-68, FR-150, FR-173.                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 3                   | TDS-001 FR-150, TDS-001 FR-173                |
| [FR-21](#fr-21--use-only-after-the-servers-declaration)      | Use only after the server's declaration     | [R-2](#references), Capabilities; TDS-001 Interfaces, `MCPClient.description`.                                                                                                                                                                                                                                                                                                                                                                                                                                        | 3                   | FR-22                                         |
| [FR-22](#fr-22--unknown-revision)                            | Unknown `revision`                          | [R-1](#references), versioning.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                                             |
| [FR-23](#fr-23--listing-remote-skills)                       | Listing remote skills                       | [R-2](#references), Listing; TDS-001 FR-19, D-103; D-66.                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 4                   | FR-21, FR-24, FR-52, TDS-001 FR-19            |
| [FR-24](#fr-24--caching-skills-results)                      | Caching skills results                      | D-3; D-39; D-81; TDS-001 FR-17, FR-172; [R-2](#references), Listing; `tests/test_mcp_skills_client.py:548-566` at f9882999.                                                                                                                                                                                                                                                                                                                                                                                           | 4                   | TDS-001 FR-172                                |
| [FR-25](#fr-25--no-retrieval-ahead-of-need)                  | No retrieval ahead of need                  | [R-3](#references), Integrity and verification.                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                                             |
| [FR-26](#fr-26--digest-and-size-verification)                | Digest and size verification                | [R-3](#references), Integrity and verification; [R-5](#references); D-13.                                                                                                                                                                                                                                                                                                                                                                                                                                             | 3                   | FR-46                                         |
| [FR-27](#fr-27--frontmatter-verification)                    | Frontmatter verification                    | [R-3](#references), Integrity and verification; D-29; D-30; D-65; D-70; D-77; `src/draive/skills/types.py:889-893` and `src/draive/mcp/skills/client.py:778-791` at fae116f; `src/draive/skills/types.py:866-906`, `911-949`, `956-992`, `src/draive/mcp/skills/client.py:685-705`, `813-832`, `tests/test_mcp_skills_client.py:1063-1087` and `tests/test_skills_lazy.py:470-482` at 7351572.                                                                                                                        | 10                  | FR-26, FR-45                                  |
| [FR-28](#fr-28--dynamic-remote-skills)                       | Dynamic remote skills                       | D-19; D-45; D-49; [R-3](#references), Skill entries.                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 3                   | FR-27                                         |
| [FR-29](#fr-29--size-limits-of-remote-skills)                | Size limits of remote skills                | D-17; D-49; [R-3](#references), Limits.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | —                                             |
| [FR-30](#fr-30--skill-identity-and-name-collisions)          | Skill identity and name collisions          | [R-2](#references), Identity; D-24; TDS-001 D-13.                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 2                   | —                                             |
| [FR-31](#fr-31--directory-reads-on-the-client)               | Directory reads on the client               | D-23; [R-3](#references), Capabilities, Directory listing; [R-2](#references). D-54. D-72.                                                                                                                                                                                                                                                                                                                                                                                                                            | 2                   | FR-44, FR-47, FR-70                           |
| [FR-32](#fr-32--no-execution-and-no-tool-grants)             | No execution and no tool grants             | [R-5](#references), Security.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | —                                             |
| [FR-33](#fr-33--untrusted-skill-content)                     | Untrusted skill content                     | D-10; [R-5](#references), Security.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | —                                             |
| [FR-34](#fr-34--failures-of-remote-skills)                   | Failures of remote skills                   | D-5; [R-2](#references), errors table; TDS-001 Exceptions.                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 2                   | —                                             |
| [FR-35](#fr-35--catalog-tool)                                | Catalog tool                                | D-10; D-21; D-77; `src/draive/mcp/skills/client.py:673-705`, `1099-1126` and `tests/test_mcp_skills_tools.py:206-225` at 7351572; [R-3](#references), Hosts: End-to-End Integration; the `ValueError` cases are derived from FR-30 (a server argument names one client, so identifiers are unique) and from D-21's wording "load up to defined skills limit, above the limit [...] provide tool search tool" (search is added above the limit, not in place of the catalog, so the catalog lists at least one skill). | 5                   | FR-23, FR-27, FR-30, FR-43, FR-56             |
| [FR-36](#fr-36--model-visible-skill-failures)                | Model-visible skill failures                | D-3; D-80; D-83; `src/draive/tools/toolbox.py:704-714`, `743-749`; `tests/test_mcp_skills_tools.py:355-372` at f9882999; `src/draive/tools/toolbox.py:729-733` and `tests/test_mcp_skills_tools.py:387-396` at 28274e28.                                                                                                                                                                                                                                                                                              | 4                   | —                                             |
| [FR-37](#fr-37--lazy-skill-model)                            | Lazy skill model                            | D-9; `src/draive/skills/types.py:310-340` (path rules kept).                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 3                   | —                                             |
| [FR-38](#fr-38--agentfrom_skill-with-lazy-instructions)      | `Agent.from_skill` with lazy instructions   | D-9; D-16; `src/draive/agents/agent.py:222-231`, `357-439`.                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 3                   | —                                             |
| [FR-39](#fr-39--observability)                               | Observability                               | `AGENTS.md`, Logging & Observability; TDS-001 FR-72, FR-73.                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 1                   | —                                             |
| [FR-40](#fr-40--tests)                                       | Tests                                       | `AGENTS.md`, Testing & CI; TDS-001 NFR-4.                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 2                   | —                                             |
| [FR-41](#fr-41--documentation)                               | Documentation                               | `AGENTS.md`, Documentation; `docs/guides/Skills.md:55`; C-3; D-49; D-64; D-68.                                                                                                                                                                                                                                                                                                                                                                                                                                        | 6                   | —                                             |
| [FR-42](#fr-42--public-exports)                              | Public exports                              | `AGENTS.md`; D-38; TDS-001 D-72; `src/draive/__init__.py:305-311`, `575-579`.                                                                                                                                                                                                                                                                                                                                                                                                                                         | 2                   | —                                             |
| [FR-43](#fr-43--loading-a-skill-by-uri)                      | Loading a skill by URI                      | [R-2](#references), Getting.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 2                   | FR-24                                         |
| [FR-44](#fr-44--reads-restricted-to-the-manifest)            | Reads restricted to the manifest            | [R-3](#references), Integrity and verification; [R-2](#references), Integrity; D-28.                                                                                                                                                                                                                                                                                                                                                                                                                                  | 2                   | FR-46, FR-52                                  |
| [FR-45](#fr-45--refresh-after-a-verification-failure)        | Refresh after a verification failure        | D-20; D-31; [R-2](#references), errors table.                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 3                   | FR-24, FR-55                                  |
| [FR-46](#fr-46--entry-held-by-a-remote-skill)                | Entry held by a remote skill                | [R-3](#references), Integrity and verification.                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 1                   | —                                             |
| [FR-47](#fr-47--read-tool)                                   | Read tool                                   | [R-3](#references), Reading; `src/draive/skills/types.py:384-395`.                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 2                   | FR-44, FR-62                                  |
| [FR-48](#fr-48--local-skill-loading)                         | Local skill loading                         | D-9; `src/draive/skills/types.py:245-302`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 3                   | —                                             |
| [FR-49](#fr-49--verified-instructions-of-a-skill)            | Verified instructions of a skill            | D-9; `src/draive/skills/types.py:455-508`; D-56; `types.py:806-853` and `tests/test_skills_lazy.py:440-466` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                               | 3                   | —                                             |
| [FR-50](#fr-50--in-memory-skills)                            | In-memory skills                            | D-15; `src/draive/skills/types.py:180-217`, `400-420`; D-56; `tests/test_skills_lazy.py:422-437` at e006f4a.                                                                                                                                                                                                                                                                                                                                                                                                          | 4                   | —                                             |
| [FR-51](#fr-51--resources-tool)                              | Resources tool                              | D-3; D-9; `src/draive/skills/types.py:361-397`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 2                   | FR-36                                         |
| [FR-52](#fr-52--invalid-remote-entries)                      | Invalid remote entries                      | [R-3](#references), Skill entries, Skill URIs; [R-4](#references); [R-8](#references); D-67; D-71; D-72; `src/draive/skills/types.py:791-811` at 2cb0a1a; `src/draive/mcp/skills/types.py:33-39`, `175-180`, `208-210`, `230-242` at fae116f.                                                                                                                                                                                                                                                                         | 10                  | —                                             |
| [FR-53](#fr-53--wrapper-lifetime-withdrawn)                  | Wrapper lifetime (withdrawn)                | Withdrawn by [D-39](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | —                   | —                                             |
| [FR-54](#fr-54--concurrent-use)                              | Concurrent use                              | derived from FR-26 and TDS-001 NFR-5.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 1                   | —                                             |
| [FR-55](#fr-55--cache-of-verified-files)                     | Cache of verified files                     | D-25; D-39; D-40; [R-3](#references), Integrity and verification.                                                                                                                                                                                                                                                                                                                                                                                                                                                     | 1                   | FR-26, TDS-001 FR-172                         |
| [FR-56](#fr-56--search-tool)                                 | Search tool                                 | D-21.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 3                   | FR-57                                         |
| [FR-57](#fr-57--search-matching)                             | Search matching                             | D-21.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 3                   | —                                             |
| [FR-58](#fr-58--skills-of-claude-code-runs)                  | Skills of Claude Code runs                  | D-26; D-45; D-64; `src/draive/claude/config.py:627-816` at 6d88d83.                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 2                   | —                                             |
| [FR-59](#fr-59--bridge-with-skills)                          | Bridge with skills                          | D-26; D-37; D-42; D-61; D-64; `src/draive/claude/_bridge.py:73-90` at a682ef1; `src/draive/claude/agent.py:550-562`; `src/draive/claude/tools.py:136`; `src/draive/claude/agent.py:557` and `src/draive/claude/_bridge.py:65-68` at 6d88d83; TDS-001 FR-82, FR-116, FR-161.                                                                                                                                                                                                                                           | 4                   | TDS-001 FR-82, TDS-001 FR-116, TDS-001 FR-161 |
| [FR-60](#fr-60--claude-code-launch-with-skills)              | Claude Code launch with skills              | D-26; `src/draive/claude/launch.py:649`, `871-880` at 6d88d83. D-53; D-58; `src/draive/claude/launch.py:871-880` at a682ef1.                                                                                                                                                                                                                                                                                                                                                                                          | 3                   | FR-61                                         |
| [FR-61](#fr-61--live-check-of-claude-code-skills)            | Live check of Claude Code skills            | D-26; A-4; A-5. D-55; [R-13](#references); D-58; D-64; D-74; [R-14](#references).                                                                                                                                                                                                                                                                                                                                                                                                                                     | 1                   | —                                             |
| [FR-62](#fr-62--activation-registry)                         | Activation registry                         | D-33; D-39; [R-3](#references), Integrity and verification.                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 3                   | FR-46                                         |
| [FR-63](#fr-63--coalesced-file-reads-withdrawn)              | Coalesced file reads (withdrawn)            | Withdrawn by [D-40](#decisions).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | —                   | —                                             |
| [FR-64](#fr-64--directory-read-pages-on-the-client)          | Directory read pages on the client          | D-35; [R-3](#references), Directory listing; TDS-001 FR-19, D-103; D-66.                                                                                                                                                                                                                                                                                                                                                                                                                                              | 3                   | FR-31, FR-70                                  |
| [FR-65](#fr-65--clients-skipped-by-the-skills-tools)         | Clients skipped by the skills tools         | D-36; D-66.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 3                   | FR-23, FR-35, FR-36, FR-39                    |
| [FR-66](#fr-66--wrapper-over-a-client-without-the-extension) | Wrapper over a client without the extension | D-39; D-43; TDS-001 FR-173.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | 2                   | TDS-001 FR-173                                |
| [FR-67](#fr-67--read-limit-of-a-dynamic-skill)               | Read limit of a dynamic skill               | D-19; D-45; [R-3](#references), Limits.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 3                   | FR-28, FR-36, FR-62                           |
| [FR-68](#fr-68--read-limit-of-the-resources-tool)            | Read limit of the resources tool            | D-49; D-45; FR-67; [R-3](#references), Limits; `src/draive/agents/agent.py:428`, `431`; `src/draive/resources/types.py:213`.                                                                                                                                                                                                                                                                                                                                                                                          | 6                   | FR-28, FR-36, FR-51                           |
| [FR-69](#fr-69--directory-reads-of-a-dynamic-skill)          | Directory reads of a dynamic skill          | D-23; D-54; [R-2](#references), errors table; [R-3](#references), Directory listing. D-72.                                                                                                                                                                                                                                                                                                                                                                                                                            | 5                   | FR-31, FR-34, FR-36, FR-47, FR-67, FR-70      |
| [FR-70](#fr-70--invalid-directory-children)                  | Invalid directory children                  | D-71; D-72; `src/draive/mcp/skills/types.py:245-258`, `src/draive/mcp/skills/client.py:555-570` at fae116f.                                                                                                                                                                                                                                                                                                                                                                                                           | 3                   | FR-39, FR-52                                  |
| [NFR-1](#nfr-1--strict-typing-and-state-rules)               | Strict typing and `State` rules             | D-5; TDS-001 NFR-1, NFR-2.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 1                   | —                                             |
| [NFR-2](#nfr-2--digests-on-the-event-loop)                   | Digests on the event loop                   | D-22; `AGENTS.md`, Concurrency & Async.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 1                   | —                                             |
| [NFR-3](#nfr-3--type-specific-helpers-on-the-class)          | Type-specific helpers on the class          | D-5; TDS-001 NFR-7.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 1                   | —                                             |

## References

Web sources were fetched on 2026-12-07; none carries a revision tag. `ext-skills` files were read at
main, commit `c040fe23ec084fbb540390f994a50c8c75e72f7b` (2026-11-29, per WebExplorer).

| ID   | Source                                                                                                                                                                                                                                                                                                |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R-1  | MCP extensions overview, `https://modelcontextprotocol.io/extensions/overview.md`                                                                                                                                                                                                                     |
| R-2  | Skills over MCP overview, `https://modelcontextprotocol.io/extensions/skills/overview.md` (TDS-001 R-14)                                                                                                                                                                                              |
| R-3  | SEP-2640 Skills Extension, `https://modelcontextprotocol.io/seps/2640-skills-extension.md` (Final)                                                                                                                                                                                                    |
| R-4  | `ext-skills` schema, `schema/beta/schema.ts` and `schema/beta/schema.json`, `github.com/modelcontextprotocol/ext-skills`, commit `c040fe2`                                                                                                                                                            |
| R-5  | `ext-skills` specification, `specification/beta/skills.mdx`, commit `c040fe2`                                                                                                                                                                                                                         |
| R-6  | Skills Over MCP Working Group charter, `https://modelcontextprotocol.io/community/skills-over-mcp/charter.md`                                                                                                                                                                                         |
| R-7  | `ext-skills` implementations list, `docs/implementations.md`, main                                                                                                                                                                                                                                    |
| R-8  | Agent Skills specification, `https://agentskills.io/specification` (undated)                                                                                                                                                                                                                          |
| R-9  | `ext-skills` README, main                                                                                                                                                                                                                                                                             |
| R-10 | [TDS-001](TDS-001-mcp-core.md), version 0.12                                                                                                                                                                                                                                                          |
| R-11 | MCP conformance suite, skills scenarios (`src/scenarios/client/skills/verification.ts`, `src/scenarios/server/skills/helpers.ts`, `src/scenarios/server/skills/manifest.ts`), `github.com/modelcontextprotocol/conformance`, main (`96a6f94`, 2026-11-10, per WebExplorer); added by PR 330           |
| R-12 | MCP 2026-07-28 Versioning and Compatibility, `https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning.md`                                                                                                                                                                           |
| R-13 | Live probe of Claude Code 2.1.346, launched as draive launches it with an `http` entry in the `initialize` control request, against a logging Streamable HTTP stub declaring skills and `resources`, macOS, reported by the coordinator on 2026-12-14 (live probe 2026-12-14; TDS-001 R-42)           |
| R-14 | Live check of FR-61 on Claude Code 2.1.348, macOS, local login, draive at e365739, three variants of the launch arguments, run by an Experimenter for the SubtaskManager with the user's authorization and reported by the coordinator on 2026-12-16 (setup and outcome in [Unverified](#unverified)) |
