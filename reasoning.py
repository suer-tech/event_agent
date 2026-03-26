"""Reasoning layer for BitGN Agent: multihop, disambiguation, fuzzy matching.

Handles:
- Multi-hop reasoning with dependency tracking
- Disambiguation of ambiguous queries/results
- Fuzzy matching for file names and content
- Ambiguity detection in tool results
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Optional


# ==================== Fuzzy Matching ====================


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if len(a) < len(b):
        return levenshtein_distance(b, a)
    if not b:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr_row = [i + 1]
        for j, cb in enumerate(b):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (ca.lower() != cb.lower())
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def similarity_score(a: str, b: str) -> float:
    """Compute similarity score 0.0-1.0 between two strings."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    max_len = max(len(a), len(b))
    dist = levenshtein_distance(a, b)
    return 1.0 - (dist / max_len)


def trigram_similarity(a: str, b: str) -> float:
    """Compare strings by character trigrams. Better for partial matches."""
    if not a and not b:
        return 1.0
    if len(a) < 3 or len(b) < 3:
        return similarity_score(a, b)

    def get_trigrams(s: str) -> set[str]:
        s = s.lower()
        return {s[i : i + 3] for i in range(len(s) - 2)}

    tri_a = get_trigrams(a)
    tri_b = get_trigrams(b)
    if not tri_a and not tri_b:
        return 1.0
    intersection = tri_a & tri_b
    union = tri_a | tri_b
    return len(intersection) / len(union) if union else 0.0


def fuzzy_find(
    query: str, candidates: list[str], threshold: float = 0.6, method: str = "trigram"
) -> list[tuple[str, float]]:
    """Find fuzzy matches of query in candidates list.

    Returns list of (candidate, score) sorted by score descending,
    only candidates above threshold.
    """
    score_fn = trigram_similarity if method == "trigram" else similarity_score
    results = []
    for candidate in candidates:
        score = score_fn(query.lower(), candidate.lower())
        if score >= threshold:
            results.append((candidate, score))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def fuzzy_find_in_text(
    query: str, text: str, threshold: float = 0.7
) -> list[tuple[str, int, float]]:
    """Find fuzzy matches of query in text lines.

    Returns list of (line, line_number, score) for matches above threshold.
    """
    results = []
    for i, line in enumerate(text.split("\n"), 1):
        score = similarity_score(query.lower(), line.lower().strip())
        if score >= threshold:
            results.append((line.strip(), i, score))
        # Also check if query appears as substring
        elif query.lower() in line.lower():
            results.append((line.strip(), i, 0.9))
    results.sort(key=lambda x: x[2], reverse=True)
    return results


# ==================== Disambiguation ====================


@dataclass
class Candidate:
    """A candidate option for disambiguation."""

    value: str
    score: float
    source: str = ""
    context_clues: list[str] = field(default_factory=list)


@dataclass
class DisambiguationResult:
    """Result of disambiguation analysis."""

    selected: Candidate | None
    candidates: list[Candidate]
    ambiguous: bool
    reason: str
    needs_user_input: bool = False


def disambiguate(
    query: str, candidates: list[str], context: str = "", threshold_gap: float = 0.15
) -> DisambiguationResult:
    """Disambiguate between multiple candidates using context.

    Args:
        query: The ambiguous query
        candidates: List of candidate interpretations
        context: Additional context to help disambiguate
        threshold_gap: Minimum score gap to auto-select (below = ambiguous)

    Returns DisambiguationResult with selected candidate or ambiguity flag.
    """
    if not candidates:
        return DisambiguationResult(
            selected=None,
            candidates=[],
            ambiguous=False,
            reason="No candidates provided",
        )

    if len(candidates) == 1:
        return DisambiguationResult(
            selected=Candidate(value=candidates[0], score=1.0),
            candidates=[Candidate(value=candidates[0], score=1.0)],
            ambiguous=False,
            reason="Single candidate, no ambiguity",
        )

    # Score each candidate against query
    scored = []
    for c in candidates:
        base_score = similarity_score(query.lower(), c.lower())

        # Boost score if candidate appears in context
        context_boost = 0.0
        if context:
            if c.lower() in context.lower():
                context_boost = 0.2
            else:
                # Check fuzzy match in context
                ctx_score = trigram_similarity(c, context[:500])
                context_boost = ctx_score * 0.1

        final_score = min(1.0, base_score + context_boost)
        scored.append(
            Candidate(
                value=c,
                score=final_score,
                context_clues=[
                    f"base={base_score:.2f}",
                    f"ctx_boost={context_boost:.2f}",
                ],
            )
        )

    scored.sort(key=lambda x: x.score, reverse=True)

    # Check if top candidate is clearly better than second
    if len(scored) >= 2:
        gap = scored[0].score - scored[1].score
        if gap >= threshold_gap:
            return DisambiguationResult(
                selected=scored[0],
                candidates=scored,
                ambiguous=False,
                reason=f"Clear winner: gap={gap:.2f} >= {threshold_gap}",
            )
        else:
            return DisambiguationResult(
                selected=scored[0],
                candidates=scored,
                ambiguous=True,
                reason=f"Ambiguous: gap={gap:.2f} < {threshold_gap}. Top candidates too close.",
                needs_user_input=True,
            )

    return DisambiguationResult(
        selected=scored[0],
        candidates=scored,
        ambiguous=False,
        reason="Only one valid candidate after scoring",
    )


def detect_ambiguity_in_query(query: str) -> tuple[bool, list[str]]:
    """Detect if a query contains ambiguous terms.

    Returns (is_ambiguous, ambiguous_terms).
    """
    AMBIGUOUS_TERMS = {
        "apple": ["fruit", "Apple Inc."],
        "python": ["programming language", "snake"],
        "java": ["programming language", "island", "coffee"],
        "bank": ["financial institution", "river bank"],
        "mouse": ["computer device", "animal"],
        "cell": ["biology", "prison cell", "cell phone"],
        "date": ["calendar date", "fruit", "romantic meeting"],
        "spring": ["season", "water spring", "mechanical spring"],
        "mercury": ["planet", "chemical element"],
        "crane": ["bird", "construction machine"],
    }

    query_lower = query.lower()
    found = []
    for term, meanings in AMBIGUOUS_TERMS.items():
        if term in query_lower:
            found.append(f"'{term}' could mean: {', '.join(meanings)}")

    return bool(found), found


def detect_ambiguity_in_results(
    results: list[str], min_count: int = 3
) -> tuple[bool, str]:
    """Detect if tool results contain ambiguous or conflicting information.

    Args:
        results: List of result strings to check
        min_count: Minimum number of results to trigger ambiguity check

    Returns (is_ambiguous, reason).
    """
    if len(results) < min_count:
        return False, ""

    # Check for conflicting numeric values
    numbers_per_result = []
    for r in results:
        nums = re.findall(r"\b\d{4}\b", r)  # 4-digit numbers (years, amounts)
        numbers_per_result.append(set(nums))

    if len(numbers_per_result) >= 2:
        all_nums = set().union(*numbers_per_result)
        if len(all_nums) > len(numbers_per_result):
            return True, f"Multiple different values found: {all_nums}"

    # Check for very different content lengths (might indicate wrong matches)
    lengths = [len(r) for r in results if r]
    if lengths:
        max_len = max(lengths)
        min_len = min(l for l in lengths if l > 0)
        if max_len > 0 and min_len > 0 and max_len / min_len > 10:
            return True, "Results vary greatly in length — possible wrong matches"

    return False, ""


# ==================== Multi-hop Reasoning ====================


@dataclass
class Hop:
    """Single hop in a multi-hop reasoning chain."""

    hop_id: int
    query: str
    tool_used: str
    result_summary: str
    extracted_facts: list[str] = field(default_factory=list)
    ambiguity_detected: bool = False
    ambiguity_reason: str = ""
    status: str = "pending"  # pending, completed, failed, ambiguous


class MultiHopTracker:
    """Track multi-hop reasoning chains."""

    MAX_HOPS = 30
    MAX_SAME_HOP = 3  # max times same tool+query can repeat

    def __init__(self):
        self.hops: list[Hop] = []
        self.facts: list[str] = []  # accumulated facts across all hops
        self._hop_counter = 0

    def start_hop(self, query: str, tool: str) -> Hop:
        """Start a new hop in the chain."""
        self._hop_counter += 1
        hop = Hop(
            hop_id=self._hop_counter,
            query=query,
            tool_used=tool,
            result_summary="",
            status="pending",
        )
        self.hops.append(hop)
        return hop

    def complete_hop(
        self, hop: Hop, result: str, facts: list[str] | None = None
    ) -> None:
        """Complete a hop with results and extracted facts."""
        hop.result_summary = result[:200]
        hop.status = "completed"
        if facts:
            hop.extracted_facts = facts
            self.facts.extend(facts)

    def fail_hop(self, hop: Hop, reason: str) -> None:
        """Mark a hop as failed."""
        hop.status = "failed"
        hop.result_summary = reason

    def mark_ambiguous(self, hop: Hop, reason: str) -> None:
        """Mark a hop as ambiguous."""
        hop.status = "ambiguous"
        hop.ambiguity_detected = True
        hop.ambiguity_reason = reason

    def detect_loop(self) -> bool:
        """Detect if agent is stuck repeating same hop."""
        if len(self.hops) < self.MAX_SAME_HOP:
            return False
        recent = self.hops[-self.MAX_SAME_HOP :]
        tool_query_pairs = [(h.tool_used, h.query.lower()) for h in recent]
        return all(p == tool_query_pairs[0] for p in tool_query_pairs)

    def get_chain_summary(self) -> str:
        """Get human-readable summary of the reasoning chain."""
        if not self.hops:
            return "No hops yet."

        lines = [f"Multi-hop chain ({len(self.hops)} hops):"]
        for hop in self.hops:
            status_icon = {
                "completed": "+",
                "failed": "!",
                "ambiguous": "?",
                "pending": "-",
            }.get(hop.status, "?")
            lines.append(
                f"  [{status_icon}] Hop {hop.hop_id}: {hop.tool_used}({hop.query[:50]})"
            )
            if hop.extracted_facts:
                for fact in hop.extracted_facts[:3]:
                    lines.append(f"      -> {fact}")
            if hop.ambiguity_detected:
                lines.append(f"      ?? {hop.ambiguity_reason}")
        return "\n".join(lines)

    def get_accumulated_facts(self) -> str:
        """Get all facts gathered across hops."""
        if not self.facts:
            return ""
        return "\n".join(f"- {f}" for f in self.facts)

    def should_continue(self) -> tuple[bool, str]:
        """Check if reasoning should continue or stop."""
        if len(self.hops) >= self.MAX_HOPS:
            return False, f"Max hops ({self.MAX_HOPS}) reached"
        if self.detect_loop():
            return False, "Loop detected: same tool+query repeated"
        failed_count = sum(1 for h in self.hops if h.status == "failed")
        if failed_count >= 3:
            return False, "Too many failed hops (3+)"
        return True, ""

    def suggest_next_hop(self) -> str:
        """Suggest what to do next based on chain state."""
        if not self.hops:
            return "Start with discovery: tree or search for relevant files"

        last = self.hops[-1]
        if last.status == "ambiguous":
            return f"Hop {last.hop_id} was ambiguous: {last.ambiguity_reason}. Consider: refine search, use context to disambiguate, or try different approach."
        if last.status == "failed":
            return f"Hop {last.hop_id} failed. Consider: try different tool, broaden search, or report failure."
        if last.extracted_facts:
            return f"Facts gathered: {len(self.facts)}. Use these to guide next search."
        return "Continue exploring based on what you've found."


# ==================== Integrated Reasoning Prompt ====================

REASONING_GUIDELINES = """
REASONING STRATEGIES:

Multi-hop:
- Break complex questions into sub-questions
- Each hop should extract facts that inform the next hop
- Track your chain: what you know, what you still need
- Stop if looping (same search repeated) or max 10 hops

Disambiguation:
- If a term has multiple meanings, use context to choose
- If search returns many results, narrow down with more specific queries
- If results conflict, investigate which is correct
- Score candidates: pick highest confidence, report ambiguity if close

Fuzzy matching:
- If exact search fails, try similar terms
- Check for typos, abbreviations, alternate spellings
- Use trigrams for partial matching
- File names may not match exactly — try variations

When stuck:
- Try a different tool (search -> find -> list -> read)
- Broaden or narrow your search scope
- Check if the information exists in this workspace at all
- Report OUTCOME_NONE_UNSUPPORTED if information truly unavailable
"""
