# Technical design specifications

Technical design specifications (`TDS`) define the components, interfaces, data models and behavior
of a draive subsystem. They follow the rules of the [specification catalog](../README.md): naming,
header, sections, requirement format and status values.

## Index

| ID                                     | Title            | Status      | Summary                                                                                                                                                                                              |
| -------------------------------------- | ---------------- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [TDS-001](TDS-001-mcp-core.md)         | MCP core         | implemented | From-scratch Model Context Protocol types, transports, client and server replacing the `mcp` SDK.                                                                                                    |
| [TDS-002](TDS-002-mcp-skills.md)       | MCP skills       | implemented | The `io.modelcontextprotocol/skills` extension on the MCP core: serving draive skills and consuming remote skills.                                                                                   |
| [TDS-003](TDS-003-mcp-tasks.md)        | MCP tasks        | implemented | The `io.modelcontextprotocol/tasks` extension on the MCP core and haiway durable jobs: serving draive tools as tasks and driving remote tasks; the job ID in task-run logs waits on haiway (RQ-H-6). |
| [TDS-004](TDS-004-guardrails-modes.md) | Guardrails modes | draft       | Required blocking, recording and redacting modes for every guardrail kind, backend assessments with near misses, one enforcement and telemetry path, and a regex PII detector.                       |
