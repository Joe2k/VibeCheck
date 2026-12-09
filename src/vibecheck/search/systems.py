"""The systems we compare. Each adds one thing to the one before (S5 and S6 each add theirs to S3 and S4)."""

from vibecheck.schema import SystemConfig

SYSTEMS: dict[str, SystemConfig] = {
    "S1": SystemConfig(query="original", retrievers=("bm25",)),  # keyword only
    "S2": SystemConfig(query="original", retrievers=("dense",)),  # meaning only
    "S3": SystemConfig(query="original", retrievers=("bm25", "dense")),  # both, merged
    "S4": SystemConfig(query="expanded", retrievers=("bm25", "dense")),  # + slang dictionary (ours)
    "S5": SystemConfig(query="rewritten", retrievers=("bm25", "dense")),  # + LLM rewrite (the bar to beat)
    "S6": SystemConfig(
        query="expanded", retrievers=("bm25", "dense"), rerank=True
    ),  # S4 + cross-encoder rerank, blended with S4's ranking
}
