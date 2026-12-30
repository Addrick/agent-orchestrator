---
name: Codebase overview (L1)
description: Component map, relationships, and key patterns — read this before drilling into architecture.md
type: reference
---

# Architecture overview

Start with the [component diagram](../architecture.mmd). The [architecture reference](architecture.md) owns implementation details, schemas and startup order.

## Follow a request

1. Discord, the web portal and help-desk agents use the shared chat engine. Gmail is a disabled proof of concept.
2. `ChatSystem` handles both streaming and collected responses. `RequestBuilder` selects tools, loads transcript history and asks the configured memory backend for relevant context.
3. `ToolLoop` streams model output through `TextEngine`. A tool can run, wait for human approval or be unavailable under the persona’s policy.
4. `TurnPersistence` records the turn. SQLite stores transcripts even when Hindsight supplies semantic memory.

See [core data flow](architecture.md#core-data-flow) for the event sequence and [key components](architecture.md#key-components) for the implementation.

## Follow work across turns

Background agents run under `AgentManager`. Zammad agents triage tickets and route notifications. Codr runs coding tasks in a sandbox and checks the results. A parked tool call can resume when a person responds or an external job finishes.

Use the [mechanism ledger](../mechanism_ledger.md) to find the durable record, resumer and gate for a workflow. Use the [capability map](../capability_map.md) to find existing implementations before adding one.

## Configure and verify

The [user guide](../user_guide.md) describes operator controls. The [configuration reference](architecture.md#config) covers wiring and defaults. The [testing guide](../testing.md) lists the checks required for a change.

See the [roadmap](roadmap.md) for planned work.
