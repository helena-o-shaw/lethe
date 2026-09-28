# Roadmap

Suggested improvements for the LLM integrations, in priority order:

1. **Keep the model catalog current.** Add a repeatable check against provider
   model listings for IDs, availability, context windows, and pricing. Flag
   retired models and pricing changes before updating the curated defaults.
2. **Exercise provider requests end to end.** Add opt-in tests with API keys
   for GPT-6 Responses tool calls, Claude signed-thinking tool continuations,
   OpenCode Go protocol routing, and OpenRouter cache markers. Keep request
   shape tests available without credentials in CI.
3. **Make capabilities explicit.** Store endpoint, protocol, sampling,
   thinking, tool, and cache support alongside model IDs instead of inferring
   behavior from model-name prefixes. Validate these settings when loading the
   catalog.
4. **Reduce the vendored SDK patch.** Track stable `genai` releases and move
   the GPT-6, Claude thinking, and per-message cache-control changes upstream
   where possible. Remove local patches once equivalent behavior is released.
5. **Improve runtime model selection.** Expose token and cost estimates for
   the selected models, make output budgets configurable, and provide a clear
   fallback when a configured model becomes unavailable.
