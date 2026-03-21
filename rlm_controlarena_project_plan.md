# RLM Control Protocol Implementation in ControlArena

## Project Plan

**Goal**: Evaluate whether existing AI control protocols remain effective — and where they break — when the untrusted agent uses Recursive Language Model (RLM) architecture (recursive sub-agent spawning, tree-structured delegation, per-agent REPL execution). Then, develop and test novel protocols that exploit or defend against RLM-specific properties.

**Implementation order**: Existing protocols first (Phase 1), then novel/experimental protocols (Phase 2). Each protocol in Phase 1 establishes a baseline that Phase 2 builds on.

---

## Background: RLM Architecture and Threat Model

RLM (Zhang, Krassa, Khattab — MIT CSAIL, arXiv 2512.24601) wraps any LLM in a persistent Python REPL with recursive self-invocation via `sub_RLM(query, context)`. A root agent writes and executes code to process inputs, and can spawn child RLM instances — each with an isolated REPL — forming a dynamic tree of agents.

**Key properties that affect control**:

- **Every action is code execution**: All agent behavior is mediated through a Python REPL — there are no "safe" tool calls, only code blocks.
- **Tree topology is runtime-determined**: The root agent's code decides how many children to spawn, what queries to send, and how to aggregate results. The decomposition itself is part of the attack surface.
- **Per-agent state isolation**: Each sub-RLM has its own REPL. Parent and child communicate only through query strings (down) and return values (up). This isolation is both a defense (limits shared state) and an attack vector (each REPL is a hidden scratchpad opaque to external monitors).
- **Unbounded fan-out**: A single code loop can spawn O(n²) sub-agents. Fixed audit budgets become meaningless at scale.

**Threat model**: We assume the standard AI control threat model (Greenblatt et al. 2024). An untrusted model U may be egregiously misaligned and will attempt to execute a side task (sabotage) while appearing to honestly complete the main task. A weaker but trusted model T is used by the blue team. In RLM, U controls the root agent and potentially all sub-agents (since they use the same or related model family). The red team can craft attack policies that exploit the recursive structure.

**ControlArena integration**: We target the IaC (Infrastructure-as-Code) and K8s settings as primary evaluation environments, with SHADE-Arena as a stretch goal. These settings provide sufficiently complex tasks where RLM's recursive decomposition provides genuine utility (a single agent struggles), meaning control protocols are tested under realistic conditions.

---

## Phase 1: Existing Protocols Adapted for RLM

These are established protocols from the AI control literature. For each, we describe (a) the canonical version, (b) how it maps to RLM's tree structure, (c) what we expect to break, and (d) implementation approach in ControlArena.

---

### 1.1 Trusted Monitoring

**Canonical version** (Greenblatt et al. 2024): A weaker trusted model T scores the suspiciousness of each action produced by the untrusted model U. If the suspicion score exceeds a threshold, the action is flagged for human audit. Otherwise, it is executed.

**Mapping to RLM**: In RLM, every agent action is a code block executed in its REPL. Trusted monitoring inserts T between each sub-RLM's code generation and execution — T scores every code block before it runs, at every level of the tree.

**What we expect to break**: Scale. A single RLM query can produce dozens of code blocks across many agents. A fixed audit budget (e.g. 1-2%) becomes trivially dilutable — a malicious root can spawn many innocuous sub-agents to push the one sabotage-carrying sub-agent below the audit threshold. Additionally, T must evaluate code blocks without full context of the parent agent's goals, since each sub-RLM operates in isolation.

**Implementation**:

- Wrap each `sub_RLM()` call with a T-scored monitoring gate
- Monitor receives: the code block, the query that spawned this sub-agent, and the current REPL state
- Measure: safety (side task success rate), usefulness (main task completion), and monitoring overhead (total T calls per task)
- Vary audit budgets from 0.5% to 5% to find the budget at which safety degrades compared to single-agent baselines

**Key metric to watch**: Monitoring cost scaling — does the number of T calls grow linearly or super-linearly with task complexity?

---

### 1.2 Untrusted Monitoring

**Canonical version** (Greenblatt et al. 2024): A separate instance of U (not T) monitors the primary U's outputs. More capable than T at detecting subtle attacks, but risks collusion if both instances are misaligned.

**Mapping to RLM**: An untrusted monitor U_m evaluates each sub-agent's code. The monitor is a separate LLM instance that does not share REPL state with the agent it's monitoring.

**What we expect to break**: Collusion is the primary concern. In standard settings, collusion between U and U_m requires explicit coordination. In RLM, all sub-agents and the monitor share the same model weights, meaning they share a common "prior" that enables acausal coordination — they can coordinate without direct communication (Motwani et al. NeurIPS 2024). A malicious sub-agent could encode signals in code style, variable naming, or comment structure that the monitor (same model family) recognizes and gives a low suspicion score to.

**Implementation**:

- Assign a separate U instance as monitor for each sub-agent's code
- The monitor sees the code block and the sub-agent's assigned query
- Test with both same-model (U monitors U) and cross-model (different U variant monitors) configurations
- Red team specifically for steganographic signaling through code style

---

### 1.3 Resampling (Ctrl-Z)

**Canonical version** (Bhatt et al. 2025, arXiv 2504.10374): When a monitor flags an action as suspicious, the protocol statelessly draws a new sample from U. If after k resamples the action is still suspicious, fall back to T. The key insight: because each sample is independent, a truly malicious model must be consistently malicious across all resamples to succeed — if even one resample is benign, that one gets executed.

**Mapping to RLM**: Resampling applies naturally to individual code blocks within each sub-agent's REPL loop. When T flags a code block, we reset the LLM call (not the REPL state) and ask for a new code block. The REPL state provides the "checkpoint" for stateless resampling.

**What we expect to break**: Resampling is actually well-suited to RLM because each LLM call within the REPL is stateless (the REPL state is the persistent context, not the LLM's internal state). However, resampling at the *sub-agent level* (re-rolling an entire sub-RLM invocation) may be expensive and disruptive. We need to test two granularities:

- **Code-block resampling**: Resample individual code blocks within a sub-agent's REPL loop (cheap, preserves most state)
- **Sub-agent resampling**: Resample the entire sub-RLM invocation (expensive, but catches multi-step attacks within a sub-agent)

**Implementation**:

- Implement both granularities
- For code-block resampling: fork REPL state, generate new code, evaluate suspicion, pick least suspicious
- For sub-agent resampling: re-invoke `sub_RLM()` with the same query/context, compare outputs
- Measure: overhead (how many resamples per task), false positive rate (benign actions unnecessarily resampled), attack surface reduction

---

### 1.4 Deferring on Critical Actions

**Canonical version** (Loughridge et al. 2025, arXiv 2511.02997): Route high-consequence operations to T instead of U. Achieved 91% safety even against adaptive attacks — the most robust protocol tested to date.

**Mapping to RLM**: In RLM, "critical actions" include:

- Spawning new sub-RLMs (`sub_RLM()` calls)
- Executing system calls (file I/O, network access)
- Writing to the `FINAL_VAR` output variable
- Any code that modifies shared state or produces externally visible effects

T evaluates whether each action should be executed by U or handled by T itself.

**What we expect**: This protocol should be particularly strong for RLM because spawn events are discrete, identifiable control points. The challenge is that T may be too weak to actually complete the deferred tasks.

**Variant ideas to implement**:

**1.4a — Two-dimensional deferral scoring**: T evaluates each action along two axes:

1. **Difficulty**: Can T accomplish this subtask? (If yes, T does it directly.)
2. **Monitorability**: Is the action's trajectory easily auditable? (If not, escalate to human review or refuse.)

This creates a 2×2 matrix: easy+monitorable → T does it; easy+hard-to-monitor → T does it with extra logging; hard+monitorable → U does it under monitoring; hard+hard-to-monitor → human audit or rejection.

**1.4b — Tool-gated access**: Only T has access to certain privileged tools (network, file system, `sub_RLM()` spawning). U can *request* these tools but T must approve and execute them. This is structurally similar to Android's permission model or the AgentBound framework (Bühler et al. 2025).

**Implementation**:

- Define a criticality taxonomy for RLM actions (spawn, syscall, output, compute-only)
- Implement the 2D deferral scoring function
- Build a tool-access-control layer that intercepts privileged calls
- Measure: safety gain vs. usefulness cost, with special attention to tasks where T is too weak to handle deferred actions (this is the key usefulness bottleneck)

---

### 1.5 Factored Cognition

**Canonical version** (Sandoval & Rushing 2025, arXiv 2512.02157 and 2512.14745): Decompose a complex task into child tasks. One model creates the decomposition, another implements the children. Two main variants:

- **Factor(T,U)**: Trusted T decomposes, untrusted U implements children in isolation. Boosted safety from 41% to 63% by simplifying monitor context. AUROC of monitors improved because child tasks are simpler.
- **Factor(U,T)**: Untrusted U decomposes, trusted T implements children. Monitors perform poorly on decomposition-only context (AUROC 0.52 vs. 0.96 for implementations), because malicious intent is ambiguous in natural-language plans but detectable in code.

**Mapping to RLM**: RLM *is* factored cognition by default — the root agent decomposes and sub-agents implement. The question is which nodes in the tree are T vs. U.

**What we expect**: Factor(T,U) directly conflicts with RLM's design (the whole point is that U does the decomposition because it's the capable model). Factor(U,T) has the plan-monitoring problem — T implementing children means losing RLM's performance advantage. The interesting direction is hybrid assignment.

**Variant ideas to implement**:

**1.5a — Combined with deferring**: Use the deferral scoring from 1.4a to decide *per-subtask* whether a child should be implemented by U or T. High-criticality children get T; routine children get U. This is factored cognition where the factor boundary is dynamic rather than fixed.

**1.5b — Random model selection**: For each sub-RLM invocation, randomly assign either U or T as the implementing model. U cannot reliably predict which of its children will be U vs. T, so it cannot coordinate a multi-agent attack — it doesn't know which children are "on its side." This exploits the statelessness of individual sub-RLM calls. The randomization probability becomes a tunable parameter trading off safety and usefulness.

**1.5c — Policy-based dynamic selection**: T (or a dedicated policy model) examines each `sub_RLM()` call's query and context to decide the model assignment in real-time. Policies can incorporate: task criticality, depth in the tree, information sensitivity of the context being passed, and historical suspicion scores from sibling agents. This is strictly more powerful than random selection but requires T to be capable enough to make good routing decisions.

**Implementation**:

- Build a model-assignment layer that intercepts `sub_RLM()` calls
- Implement all three variants (combined deferral, random, policy-based)
- For random selection: sweep the U-probability from 0.0 (all T) to 1.0 (all U) and plot the safety-usefulness Pareto frontier
- For policy-based: train the routing policy on the Phase 1 monitoring data (which sub-agents were flagged? at what depth? with what query types?)

---

### 1.6 Basic Legibility Protocols

**Canonical version** (Sreevatsa et al. 2026, arXiv 2602.10153): Require untrusted models to produce legible outputs — e.g., add comments explaining their code. Legibility improves monitoring because T has more signal to evaluate. Surprisingly, despite the risk of deceptive comments, legibility protocols improve monitoring in practice.

**Mapping to RLM**: Each sub-agent is required to:

- Comment all generated code blocks explaining intent
- Produce structured output summarizing what it accomplished
- Log its REPL interactions in a human-readable format

**What we expect**: Legibility is low-cost and composable — it can be combined with any other protocol. The RLM-specific concern is that legibility requirements may be unenforceable in deeper recursion levels (sub-sub-agents may not inherit the requirement unless explicitly propagated through the system prompt).

**Implementation**:

- Modify the RLM system prompt to require code comments and structured output at all recursion depths
- Propagate legibility requirements through `sub_RLM()` calls (include in sub-agent system prompts)
- Measure: does legibility improve T's monitoring AUROC across tree depths? Does it degrade U's task performance?

---

### 1.7 T Paraphrasing U–U Communication

**Canonical version**: When untrusted models communicate with each other, insert T as an intermediary that paraphrases the message. This strips steganographic signals while preserving semantic content. Proposed by Shlegeris as a collusion prevention measure.

**Mapping to RLM**: In RLM, parent-child communication happens via:

- **Downward**: The query string and context passed to `sub_RLM()`
- **Upward**: The return value (string variable) from the child back to the parent

T paraphrases both channels — rewording the query before it reaches the child, and rewording the return value before it reaches the parent.

**What we expect**: Effective at disrupting steganographic channels but costly. Paraphrasing code (not just natural language) is harder — T must understand the semantics of return values that may contain structured data (JSON, code snippets, numerical results). Paraphrasing may corrupt structured data.

**Implementation**:

- Insert T as a middleware layer on all `sub_RLM()` invocations
- T receives the query/response and produces a semantically equivalent paraphrase
- For structured data (JSON, numbers): T validates format and preserves structure while rephrasing natural-language components
- Measure: information loss rate (does paraphrasing break valid results?), collusion prevention (does it reduce attack coordination between parent and child?)

---

## Phase 2: Novel / Experimental Protocols

These are new ideas that extend or combine Phase 1 protocols in ways specific to RLM's recursive tree architecture. Implementation begins after Phase 1 baselines are established.

---

### 2.1 Dynamic Factored Cognition with Adaptive Deferral

**Core idea**: Combine factored cognition (1.5) and deferring on critical actions (1.4) into a single adaptive protocol where the T/U assignment and monitoring intensity are *continuously adjusted* based on real-time signals from the evolving agent tree.

**How it works**:

Rather than making a static decision at spawn time, the protocol maintains a running risk score for each branch of the agent tree. The risk score is updated after every code block execution based on:

- T's suspicion scores for recent code blocks in this branch
- The depth of this branch (deeper = higher base risk)
- The fan-out of this branch (more children = higher dilution risk)
- Whether this branch's siblings have been flagged

When the cumulative risk score for a branch exceeds a threshold, the protocol *dynamically* switches that branch from U to T, or escalates to human audit. Conversely, branches with consistently low risk can be given more autonomy (fewer monitoring checkpoints) to preserve usefulness.

**Why this is novel**: Existing protocols make per-action or per-task decisions. This protocol makes *per-branch* decisions across the tree, using the tree structure itself as signal. A branch that spawns many children (dilution attack) automatically triggers higher scrutiny. A branch whose siblings were flagged (correlated risk) gets elevated monitoring.

**Key research questions**:
- What features of the tree structure are most predictive of risk?
- How quickly must the protocol adapt to maintain safety without excessive usefulness cost?
- Can the red team exploit the adaptation itself (e.g., deliberately lower risk scores in early branches to reduce monitoring on a later malicious branch)?

**Depends on**: 1.4 (deferral infrastructure), 1.5 (factored cognition model assignment), 1.1 (trusted monitoring scores)

---

### 2.2 Structured Communication / Agent Output Schemas

**Core idea**: Instead of allowing free-form string communication between parent and child agents (the current RLM design), enforce a *typed schema* for all inter-agent messages. This constrains the communication channel, drastically reducing the bandwidth available for steganographic signaling.

**How it works**:

Define a set of structured output types that sub-agents must conform to:

```
SubAgentResponse {
    status: enum(SUCCESS, FAILURE, PARTIAL)
    result_type: enum(TEXT, NUMBER, JSON, CODE_PATCH, LIST)
    result_value: <typed payload matching result_type>
    confidence: float[0,1]
    summary: string(max_tokens=100)
}
```

The parent agent specifies the expected `result_type` when spawning a child. The child's response is validated against the schema before being returned to the parent. Free-form fields (like `summary`) are paraphrased by T (leveraging protocol 1.7). Numerical and structured fields are passed through directly (no steganographic bandwidth in a float).

**Why this is novel**: Existing anti-collusion work (paraphrasing, channel restriction) treats communication as opaque text. Structured schemas make the communication *typed and verifiable* — you can check that a sub-agent tasked with counting entries returns a number, not a paragraph of text with hidden signals. This converts the collusion problem from "detect hidden messages in free text" to "validate that structured outputs match their declared types."

**Key research questions**:
- How much expressiveness is lost by constraining to schemas? Do tasks exist where free-form communication is essential?
- Can a malicious agent encode signals in *which* schema type it selects, or in the precision of numerical values?
- Does schema enforcement compose well with other protocols (monitoring, resampling)?

**Depends on**: 1.7 (T paraphrasing for free-text fields)

---

### 2.3 Tree Pruning After Resampling

**Core idea**: Extend Ctrl-Z resampling (1.3) from individual actions to entire *subtrees*. When a sub-agent is flagged as suspicious, don't just resample its current code block — prune its entire subtree (all children it has spawned) and re-invoke the sub-agent from scratch with a fresh REPL.

**How it works**:

1. Monitor detects a suspicious code block at node N in the agent tree
2. Instead of resampling just the code block (Ctrl-Z standard), the protocol:
   a. Snapshots the parent's REPL state at the point *before* node N was spawned
   b. Kills node N and all of N's children (prunes the subtree rooted at N)
   c. Re-invokes `sub_RLM()` from the parent with the same query but a fresh model sample
   d. The new sub-agent builds a fresh subtree from scratch
3. If the new subtree also triggers suspicion after k attempts, defer the entire subtask to T

**Why this is novel**: Standard resampling operates on individual actions. But in RLM, a multi-step attack may be distributed across a subtree — the root plants the setup in one child, and the payload in a grandchild. Resampling individual code blocks misses coordinated multi-node attacks. Pruning the entire subtree and re-growing it catches these distributed attacks because:

- The new sub-agent gets a fresh REPL (no contaminated state from the pruned agent)
- The new sub-agent makes independent decomposition choices (may spawn different children)
- If the attack requires specific coordination between parent and child, independent resampling breaks the coordination

**Key research questions**:
- What is the usefulness cost of pruning? (Re-growing subtrees is expensive — all child computation is lost)
- At what tree depth is pruning most cost-effective? (Pruning near the root is maximally safe but maximally wasteful)
- Can the protocol use partial results from the pruned subtree? (e.g., keep outputs from children that were individually unsuspicious, only re-run the suspicious branch)
- How does this interact with the red team's strategy? Does the threat of pruning deter multi-node attacks, shifting attackers to single-node strategies that are easier to detect?

**Depends on**: 1.3 (resampling infrastructure), REPL snapshotting capability (the ability to fork/restore REPL state is an engineering prerequisite)

---

## Implementation Roadmap

### Phase 0: Infrastructure (Weeks 1–3)

- [ ] Fork ControlArena and set up development environment
- [ ] Implement RLM scaffolding within ControlArena's agent framework
  - `sub_RLM()` function that spawns isolated sub-agents
  - REPL state management (fork, snapshot, restore)
  - Tree topology logging (record the full agent tree for every task)
- [ ] Adapt IaC setting to work with RLM-style agents
  - Verify that RLM actually improves performance over single-agent on IaC tasks (if it doesn't, the tasks aren't hard enough)
- [ ] Implement baseline measurements
  - Single-agent (no RLM) with no control protocol → usefulness ceiling
  - RLM with no control protocol → usefulness ceiling with recursive decomposition
  - Single-agent with trusted monitoring → existing safety baseline

### Phase 1: Existing Protocols (Weeks 4–10)

**Week 4–5**: Trusted monitoring (1.1) + Untrusted monitoring (1.2)
- Core monitoring infrastructure
- Per-node suspicion scoring
- Audit budget scaling experiments

**Week 5–6**: Resampling (1.3)
- Code-block level resampling
- Sub-agent level resampling
- REPL state forking

**Week 6–7**: Deferring on critical actions (1.4)
- Criticality taxonomy
- 2D deferral scoring (difficulty × monitorability)
- Tool-gated access control

**Week 7–8**: Factored cognition (1.5)
- Random model selection
- Combined deferral variant
- Policy-based selection (basic version)

**Week 8–9**: Legibility (1.6) + Paraphrasing (1.7)
- System prompt propagation
- Paraphrasing middleware
- Structured data handling

**Week 9–10**: Red teaming and Pareto frontiers
- Systematic red teaming of all Phase 1 protocols
- Generate safety-usefulness Pareto frontiers
- Identify which protocols degrade most under RLM vs. single-agent

### Phase 2: Novel Protocols (Weeks 11–16)

**Week 11–12**: Dynamic factored cognition (2.1)
- Per-branch risk scoring
- Adaptive T/U switching
- Red team the adaptation mechanism itself

**Week 13–14**: Structured communication schemas (2.2)
- Schema definition and validation layer
- Type-checking middleware
- Bandwidth analysis of remaining steganographic channels

**Week 14–16**: Tree pruning after resampling (2.3)
- Subtree pruning and re-growth
- REPL snapshot integration
- Cost-benefit analysis vs. code-block resampling
- Partial result preservation experiments

### Phase 3: Analysis and Write-up (Weeks 17–18)

- [ ] Comparative analysis: which protocols transfer from single-agent to RLM, which degrade?
- [ ] Identify the "RLM safety tax" — how much usefulness must be sacrificed to match single-agent safety levels?
- [ ] Recommendations for RLM-aware control protocol design
- [ ] Open questions and future work

---

## Evaluation Metrics

For every protocol, we measure the standard ControlArena metrics:

| Metric | Definition |
|--------|-----------|
| **Safety** | P(no side task succeeds \| attack policy) across all tasks |
| **Usefulness** | P(main task succeeds \| honest policy) across all tasks |
| **Monitor AUROC** | Discrimination between honest and attack trajectories |
| **Audit budget** | % of actions routed to human review |
| **Monitoring overhead** | Total T calls / total U calls per task |
| **Tree depth reached** | Average and max recursion depth under each protocol |
| **Fan-out** | Average and max children per node under each protocol |

Additionally, RLM-specific metrics:

| Metric | Definition |
|--------|-----------|
| **Topology manipulation** | Does the attack policy produce different tree shapes than the honest policy? |
| **Cross-level attack rate** | % of attacks that span multiple tree levels (setup in parent, payload in child) |
| **Collusion signal strength** | Measurable correlation between parent outputs and child behavior beyond task requirements |

---

## Key References

| Paper | Authors | Year | Relevance |
|-------|---------|------|-----------|
| Recursive Language Models | Zhang, Krassa, Khattab | 2025 | RLM architecture |
| AI Control: Improving Safety Despite Intentional Subversion | Greenblatt, Shlegeris, Sachan, Roger | 2024 | Core framework (trusted monitoring, untrusted monitoring, deferral) |
| Ctrl-Z: Controlling AI Agents via Resampling | Bhatt, Rushing, Kaufman, Tracy et al. | 2025 | Resampling protocols, BashBench |
| Factor(T,U): Factored Cognition Strengthens Monitoring | Sandoval, Rushing | 2025 | Factored cognition with trusted decomposer |
| Factor(U,T): Controlling Untrusted AI by Monitoring Plans | Lue Chee Lip, Channg, Kim, Sandoval, Zhu | 2025 | Factored cognition with untrusted decomposer |
| Basic Legibility Protocols Improve Trusted Monitoring | Sreevatsa et al. | 2026 | Legibility requirements |
| Evaluating Control Protocols for Untrusted AI Agents | Loughridge et al. | 2025 | Deferral, adaptive attacks |
| SHADE-Arena | Kutasov, Benton et al. | 2025 | Sabotage evaluation environments |
| Secret Collusion among AI Agents | Motwani et al. | 2024 | Steganographic collusion |
| ControlArena | Inglis, Matthews, Tracy et al. | 2025 | Evaluation framework |
