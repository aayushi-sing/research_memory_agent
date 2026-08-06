"""
query_engine.py
Send retrieved chunks + user query to Groq LLaMA and return the answer.
Supports three reasoning modes: answer, connect, contradict.
"""

'''import os
from groq import Groq
from typing import List, Dict

MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPTS = {
    "answer": """You are a Research Memory Agent with access to a semantic memory store.
Answer the user's question using ONLY the retrieved memory passages provided.
For each key insight, cite which document it came from using [Source: filename].
End your response with a bold '## Memory Synthesis' section that summarises the core takeaway in 2-3 sentences.""",

    "connect": """You are a research synthesis expert analysing a set of academic documents.
Your task: identify recurring themes, shared concepts, and conceptual bridges across the retrieved passages.
Structure your response as:
1. **Recurring Themes** — ideas that appear in multiple sources
2. **Conceptual Bridges** — how the ideas connect across papers
3. **Emerging Pattern** — the meta-insight that spans all sources
Always cite which documents share each idea.""",

    "contradict": """You are a critical research analyst.
Your task: detect contradictions, disagreements, or tensions between the retrieved passages.
Structure your response as:
- Start with 'CONTRADICTION DETECTED:' or 'NO CONTRADICTION FOUND' on the first line.
- List each conflict with: Claim A (source) vs Claim B (source) — Explanation
- End with a brief note on why these contradictions might exist (different methodology, time period, scope, etc.)""",
}


def _get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")
    return Groq(api_key=api_key)


def build_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a readable context block for the LLM."""
    parts = []
    for c in chunks:
        parts.append(
            f"[Source: {c['filename']} | chunk {c['chunk_index']} | relevance {int(c['score']*100)}%]\n{c['text']}"
        )
    return "\n\n---\n\n".join(parts)


def run_query(query: str, chunks: List[Dict], mode: str = "answer") -> str:
    """
    Send query + retrieved context to Groq and return the answer string.
    mode: 'answer' | 'connect' | 'contradict'
    """
    if not chunks:
        return "No relevant memory found. Try uploading more documents or rephrasing your query."

    if mode not in SYSTEM_PROMPTS:
        mode = "answer"

    context = build_context(chunks)
    client  = _get_client()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPTS[mode]},
            {
                "role": "user",
                "content": f"User Query: {query}\n\n=== Retrieved Memory ===\n\n{context}",
            },
        ],
        temperature=0.3,
        max_tokens=1200,
    )
    return response.choices[0].message.content'''

"""
query_engine.py

LLM-based reasoning layer for the Research Memory Agent.

Takes semantically retrieved document chunks and a user query,
constructs grounded context, and uses Groq-hosted LLaMA for
cross-document research synthesis.

Supported modes:
    - answer: direct evidence-grounded question answering
    - connect: cross-document theme and relationship discovery
    - contradict: claim comparison and contradiction analysis
"""

import os
from typing import Dict, List

from groq import Groq


MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1200
TEMPERATURE = 0.2


# ---------------------------------------------------------------------
# Shared grounding rules
# ---------------------------------------------------------------------

COMMON_RULES = """
Use only the retrieved passages as evidence for your response.

Evidence guidelines:
- Treat each passage's filename as the uploaded source document.
- A passage may mention external papers, authors, models, datasets,
  benchmarks, or citations. Do not treat these as uploaded documents.
- Distinguish the source paper's own claims and findings from related
  work, bibliography entries, examples, prompts, and dataset descriptions.
- Prioritize primary claims, methods, experimental findings, and conclusions.
- Do not infer claims that are unsupported by the retrieved evidence.
- If the available evidence is insufficient, state that clearly.
- Cite important claims using the supplied source filename and chunk number.

For cross-document claims:
- Evidence must come from at least two distinct source documents.
- Multiple chunks from one document do not establish a cross-document pattern.
- Shared citations, author names, or references do not by themselves
  constitute a shared research idea.

Keep the response concise, analytical, and grounded in the evidence.
"""


SYSTEM_PROMPTS = {
    "answer": f"""
You are the reasoning component of a research memory system.

Answer the user's question by synthesizing the retrieved passages from
uploaded academic documents.

{COMMON_RULES}

When multiple documents are relevant:
1. Identify the relevant contribution or finding from each source.
2. Compare or connect those findings where supported.
3. Produce a direct synthesis that answers the user's question.

Do not claim that an idea appears across all papers unless the retrieved
evidence supports that claim across all relevant source documents.

End the response with:

## Memory Synthesis

Summarize the strongest evidence-supported conclusion in 2-3 sentences.
""",

    "connect": f"""
You are a research synthesis analyst.

Identify meaningful recurring themes, conceptual relationships, and
connections across the retrieved academic passages.

{COMMON_RULES}

A recurring theme must be supported by evidence from at least two
distinct uploaded documents.

For each connection:
1. Explain what one source contributes.
2. Explain what another source contributes.
3. Describe the relationship between those ideas.

Use this structure:

## Recurring Themes
Identify themes supported across multiple source documents.

## Conceptual Bridges
Explain how methods, findings, or ideas from different documents connect.

## Emerging Pattern
Describe the strongest higher-level pattern supported by the evidence.

If the retrieved passages do not support a meaningful cross-document
connection, state that instead of forcing one.
""",

    "contradict": f"""
You are a research claim-comparison analyst.

Compare claims from the retrieved academic passages and determine
whether they agree, differ, create tension, or directly contradict
one another.

{COMMON_RULES}

Use these definitions:

AGREEMENT
The claims are compatible and support similar conclusions.

DIFFERENT APPROACH
The documents use different methods, architectures, or techniques,
but their claims can reasonably both be true.

TENSION
The documents favor competing interpretations or approaches, but the
claims are not directly mutually exclusive.

CONTRADICTION
The documents make mutually incompatible claims about the same issue
under sufficiently comparable conditions.

Different methods or architectures are not automatically contradictions.

Only classify a contradiction when the retrieved evidence supports
two incompatible claims concerning the same underlying issue.

Begin with exactly one of:

CONTRADICTION DETECTED

or

NO DIRECT CONTRADICTION FOUND

Then report only relationships supported by the evidence using:

[AGREEMENT]
Source A vs Source B
Explanation

[DIFFERENT APPROACH]
Source A vs Source B
Explanation

[TENSION]
Source A vs Source B
Explanation

[CONTRADICTION]
Claim A (source) vs Claim B (source)
Explanation

End with a brief overall assessment.
""",
}


def _get_client() -> Groq:
    """Return an authenticated Groq client."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not configured. "
            "Set it as an environment variable before running the application."
        )

    return Groq(api_key=api_key)


def build_context(chunks: List[Dict]) -> str:
    """
    Convert retrieved chunks into structured evidence for the LLM.

    Each passage retains its source document, chunk index, and retrieval
    relevance so generated answers can remain traceable to memory.
    """

    passages = []

    for chunk in chunks:
        filename = chunk.get("filename", "unknown")
        chunk_index = chunk.get("chunk_index", "unknown")
        score = chunk.get("score", 0.0)
        text = chunk.get("text", "").strip()

        if not text:
            continue

        relevance = max(0, min(100, round(score * 100)))

        passages.append(
            "\n".join(
                [
                    "[Retrieved Passage]",
                    f"Source: {filename}",
                    f"Chunk: {chunk_index}",
                    f"Relevance: {relevance}%",
                    "",
                    text,
                ]
            )
        )

    return "\n\n---\n\n".join(passages)


def _get_source_documents(chunks: List[Dict]) -> List[str]:
    """Return unique source filenames represented in retrieved chunks."""

    return sorted(
        {
            chunk["filename"]
            for chunk in chunks
            if chunk.get("filename")
        }
    )


def run_query(
    query: str,
    chunks: List[Dict],
    mode: str = "answer",
) -> str:
    """
    Generate an evidence-grounded response from retrieved memory.

    Args:
        query:
            User's research question.

        chunks:
            Retrieved semantic-memory chunks. Each chunk is expected
            to contain text, filename, chunk_index, and score.

        mode:
            Reasoning strategy to use. Supported values are
            ``answer``, ``connect``, and ``contradict``.

    Returns:
        Generated research synthesis as a string.
    """

    query = query.strip()

    if not query:
        return "Please enter a research question."

    if not chunks:
        return (
            "No relevant memory was found. "
            "Try uploading additional documents or rephrasing the query."
        )

    if mode not in SYSTEM_PROMPTS:
        mode = "answer"

    context = build_context(chunks)

    if not context:
        return "The retrieved memory did not contain usable text passages."

    source_documents = _get_source_documents(chunks)

    source_list = "\n".join(
        f"- {filename}" for filename in source_documents
    )

    user_prompt = f"""
User query:
{query}

Uploaded source documents represented in this retrieval:
{source_list}

Only the filenames listed above represent uploaded source documents.
Other paper titles, authors, or publications appearing inside passages
may be citations or related work.

Retrieved evidence:

{context}

Using only this evidence, answer the user query according to the
requested reasoning mode.
""".strip()

    client = _get_client()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPTS[mode],
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )

    content = response.choices[0].message.content

    if not content:
        return "The language model returned an empty response."

    return content.strip()