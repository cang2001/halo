# Do feature gains depend on knowing what the variables mean?

If a model's formulas help because it knows the physics or economics behind a task, hiding the variables' meaning should remove the help. If they help because the model searches shapes generically, masking should change little, and a classical search should do as well. This study asks the question for the ten suite tasks, for untuned Qwen and for a frontier model, and scores every arm against the classical-ceiling selection. [Ceiling protocol](../classical-ceiling/protocol.md) · [Ten-task prompts](../domain-suite/protocol.md)

## Prompts

The named prompt is the ten-task screen's task-only prompt, unchanged. The masked prompt is the same text with three changes: the title becomes "Numeric prediction task", the description becomes "Predict a numeric target from the anonymous numeric inputs listed below.", and each input becomes `x1` to `xk` in the original order, described only as "numeric input". The grammar instructions, format example and system message are identical. Masked formulas are translated back to the real identifiers before scoring; an unknown name stays unknown and fails as it would in a named reply.

## Arms

| Arm | Source | Sets per task |
|---|---|---|
| Qwen, named | The frozen task-only replies of the ten-task screen, seeds 17 and 83 | 2 |
| Qwen, masked | New replies from the same pinned Q4_K_M checkpoint, llama.cpp build 13056, sampling and seeds | 2 |
| Frontier, named | Claude Opus 5.5 (`claude-opus-5-5`), two independent calls per task | 2 |
| Frontier, masked | The same model and procedure on masked prompts | 2 |

Codex, which wrote the earlier reference proposals, is not available for new masked calls, so the frontier arm uses a different model whose named and masked calls are matched. Each frontier call runs the Claude Code CLI in print mode from an empty temporary directory with no tools, no settings, no MCP servers and no saved session, so the model sees only the prompt. Every reply, its token usage and the model identifier the service reports are saved. A failed call is recorded as an empty set; there are no retries, as for Qwen.

## Scoring and decision

Each task runs the ceiling study's validation selection with these four arms and the frozen Codex sets added to its candidates, then scores the frozen choices on test with paired whole-group intervals; the family is the ten tasks. Each arm's plan is its best feature set on validation, and its policy chooses between that plan and the strong classical champion on validation.

The primary comparison is each named plan against its masked counterpart on held-out MSE. Meaning matters for a task when the named plan beats the masked plan by at least 10% and the familywise lower limit exceeds zero. Secondary: every plan and policy against the strong champion.

## Disclosures

No masked reply, frontier reply or held-out outcome of this study existed when this protocol was committed. The ceiling study's validation stage had been run locally, and its official validation was running, so validation-stage strong champions for these tasks were known.
