"""
reasoning.py

Use spaCy NLP to extract meaningful research concepts, named entities,
and noun phrases from retrieved text chunks.

Powers:
- Key concept detection
- Cross-document concept discovery
- Knowledge graph construction

Designed to avoid treating author names, dates, numbers, and generic
research terms as meaningful concepts.
"""

'''from typing import List, Dict
import re
import spacy


# ---------------------------------------------------------
# spaCy model
# ---------------------------------------------------------

_nlp = None


def _get_nlp():
    """
    Load the spaCy model lazily.

    Components that are not required for concept extraction are
    excluded to reduce memory usage.
    """
    global _nlp

    if _nlp is None:
        try:
            _nlp = spacy.load(
                "en_core_web_sm",
                exclude=["lemmatizer", "attribute_ruler"]
            )

        except OSError:
            raise OSError(
                "spaCy model not found. "
                "Run: python -m spacy download en_core_web_sm"
            )

    return _nlp


# ---------------------------------------------------------
# Concept normalization
# ---------------------------------------------------------

def normalize_concept(concept: str) -> str:
    """
    Normalize concept strings so small formatting differences
    do not prevent cross-document matches.

    Example:
        retrieval-augmented generation
        retrieval augmented generation

    Both become:
        retrieval augmented generation
    """

    concept = concept.lower().strip()

    # Treat hyphenated/non-hyphenated phrases similarly
    concept = concept.replace("-", " ")

    # Remove excessive whitespace
    concept = re.sub(r"\s+", " ", concept)

    # Remove surrounding punctuation
    concept = concept.strip(".,;:()[]{}\"'")

    return concept


# ---------------------------------------------------------
# Generic concepts to ignore
# ---------------------------------------------------------

GENERIC_CONCEPTS = {
    "paper",
    "papers",
    "study",
    "studies",
    "result",
    "results",
    "method",
    "methods",
    "approach",
    "approaches",
    "model",
    "models",
    "system",
    "systems",
    "author",
    "authors",
    "work",
    "works",
    "data",
    "information",
    "example",
    "examples",
    "experiment",
    "experiments",
    "section",
    "figure",
    "figures",
    "table",
    "tables",
    "task",
    "tasks",
}


# ---------------------------------------------------------
# Concept extraction
# ---------------------------------------------------------

def extract_concepts(
    text: str,
    top_n: int = 15
) -> List[str]:
    """
    Extract meaningful research concepts from text.

    Uses:
    - selected named entities
    - noun phrases

    Filters:
    - people / author names
    - dates
    - numbers
    - generic research terms
    - extremely long noun phrases

    Concepts are ranked primarily by frequency rather than
    phrase length.
    """

    if not text or not text.strip():
        return []

    nlp = _get_nlp()

    # Limit text processed by spaCy for speed and memory efficiency.
    doc = nlp(text[:5000])

    concept_counts: Dict[str, int] = {}

    # -----------------------------------------------------
    # Named entities
    # -----------------------------------------------------

    # PERSON is intentionally excluded.
    #
    # This prevents author names such as:
    #   Ilya Polosukhin
    #   Jakob Uszkoreit
    #
    # from appearing as research concepts.

    allowed_entity_types = {
        "ORG",
        "PRODUCT",
        "EVENT",
        "WORK_OF_ART",
        "LAW",
        "NORP",
    }

    for ent in doc.ents:

        if ent.label_ not in allowed_entity_types:
            continue

        concept = normalize_concept(ent.text)

        if not concept:
            continue

        if len(concept) <= 3:
            continue

        if concept in GENERIC_CONCEPTS:
            continue

        concept_counts[concept] = (
            concept_counts.get(concept, 0) + 1
        )

    # -----------------------------------------------------
    # Noun phrases
    # -----------------------------------------------------

    for chunk in doc.noun_chunks:

        useful_tokens = []

        for token in chunk:

            # Ignore punctuation
            if token.is_punct:
                continue

            # Remove most stop words such as:
            # the, a, this, that, these...
            #
            # Keep nouns/proper nouns even when spaCy considers
            # them stop words.
            if token.is_stop and token.pos_ not in (
                "NOUN",
                "PROPN",
                "ADJ"
            ):
                continue

            useful_tokens.append(token.text)

        phrase = normalize_concept(
            " ".join(useful_tokens)
        )

        if not phrase:
            continue

        # Ignore extremely short concepts
        if len(phrase) <= 3:
            continue

        # Ignore generic research words
        if phrase in GENERIC_CONCEPTS:
            continue

        words = phrase.split()

        # Very long noun chunks are usually sentences/fragments
        # rather than useful concepts.
        if len(words) > 5:
            continue

        # Ignore concepts containing only numbers
        if all(
            word.replace(".", "").isdigit()
            for word in words
        ):
            continue

        concept_counts[phrase] = (
            concept_counts.get(phrase, 0) + 1
        )

    # -----------------------------------------------------
    # Rank concepts
    # -----------------------------------------------------

    # Frequency is more meaningful than simply selecting the
    # longest phrases.
    #
    # Phrase length is used only as a secondary tie breaker.

    ranked = sorted(
        concept_counts.items(),
        key=lambda item: (
            item[1],
            len(item[0])
        ),
        reverse=True
    )

    return [
        concept
        for concept, _ in ranked[:top_n]
    ]


# ---------------------------------------------------------
# Extract concepts per document
# ---------------------------------------------------------

def extract_concepts_from_chunks(
    chunks: List[Dict]
) -> Dict[str, List[str]]:
    """
    Extract concepts separately for each document represented
    in the retrieved chunk list.

    Input chunk format:

        {
            "filename": "paper.pdf",
            "text": "..."
        }

    Returns:

        {
            "paper1.pdf": [...],
            "paper2.pdf": [...]
        }
    """

    doc_texts: Dict[str, str] = {}

    for chunk in chunks:

        filename = chunk.get("filename")
        text = chunk.get("text", "")

        if not filename or not text:
            continue

        if filename not in doc_texts:
            doc_texts[filename] = text
        else:
            doc_texts[filename] += " " + text

    return {
        filename: extract_concepts(text)
        for filename, text in doc_texts.items()
    }


# ---------------------------------------------------------
# Find shared concepts
# ---------------------------------------------------------

def find_shared_concepts(
    doc_concepts: Dict[str, List[str]]
) -> Dict[str, List[str]]:
    """
    Find concepts appearing in two or more documents.

    Concept normalization ensures that formatting differences
    such as:

        retrieval-augmented generation

    and:

        retrieval augmented generation

    are treated as the same concept.

    Returns:

        {
            "retrieval augmented generation": [
                "rag.pdf",
                "memgpt.pdf"
            ]
        }
    """

    concept_docs: Dict[str, set] = {}

    for document, concepts in doc_concepts.items():

        for concept in concepts:

            normalized = normalize_concept(concept)

            if not normalized:
                continue

            if normalized not in concept_docs:
                concept_docs[normalized] = set()

            concept_docs[normalized].add(document)

    # Keep only concepts occurring across 2+ documents.
    shared = {
        concept: sorted(documents)
        for concept, documents in concept_docs.items()
        if len(documents) >= 2
    }

    # Put concepts appearing in the largest number of documents
    # first. Longer concepts are used only as a secondary
    # tie breaker.
    shared = dict(
        sorted(
            shared.items(),
            key=lambda item: (
                len(item[1]),
                len(item[0])
            ),
            reverse=True
        )
    )

    return shared'''

"""
reasoning.py

Concept extraction utilities for the Research Memory Agent.

Uses spaCy to identify meaningful research concepts from retrieved
document chunks. The extracted concepts support cross-document
analysis and knowledge graph construction.
"""

import re
from typing import Dict, List, Set

import spacy


_nlp = None


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

GENERIC_CONCEPTS = {
    "paper",
    "papers",
    "study",
    "studies",
    "result",
    "results",
    "method",
    "methods",
    "approach",
    "approaches",
    "model",
    "models",
    "system",
    "systems",
    "author",
    "authors",
    "work",
    "works",
    "data",
    "information",
    "example",
    "examples",
    "experiment",
    "experiments",
    "section",
    "figure",
    "figures",
    "table",
    "tables",
    "task",
    "tasks",
}


ALLOWED_ENTITY_TYPES = {
    "ORG",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "NORP",
}

_CITATION_PATTERNS = [
    re.compile(r"\([A-Z][a-zA-Z.,&\s]{2,60}?\d{4}[a-z]?\)"),
    re.compile(r"\b[A-Z][a-zA-Z\-]+(?:\s+(?:and|&)\s+[A-Z][a-zA-Z\-]+)?\s+et al\.?"),
]


def _strip_citations(text: str) -> str:
    for pattern in _CITATION_PATTERNS:
        text = pattern.sub(" ", text)
    return text


_ORG_WORDS = {"university", "institute", "lab", "labs", "inc", "corp",
              "group", "team", "association", "society", "journal",
              "conference", "workshop", "proceedings", "foundation"}


def _looks_like_person_name(text: str) -> bool:
    words = text.split()
    if not (1 <= len(words) <= 3):
        return False
    if any(w.lower() in _ORG_WORDS for w in words):
        return False
    return all(w[0].isupper() and w[1:].isalpha() for w in words if w)

# ---------------------------------------------------------------------
# spaCy model
# ---------------------------------------------------------------------

def _get_nlp():
    """
    Lazily load the spaCy English model.

    Components that are not required for concept extraction are
    excluded to keep the NLP pipeline lightweight.
    """
    global _nlp

    if _nlp is None:
        try:
            _nlp = spacy.load(
                "en_core_web_sm",
                exclude=["lemmatizer", "attribute_ruler"],
            )
        except OSError as exc:
            raise OSError(
                "spaCy model 'en_core_web_sm' is not installed. "
                "Run: python -m spacy download en_core_web_sm"
            ) from exc

    return _nlp


# ---------------------------------------------------------------------
# Concept normalization
# ---------------------------------------------------------------------

def normalize_concept(concept: str) -> str:
    """
    Normalize concept text for consistent cross-document matching.

    For example:

        retrieval-augmented generation
        retrieval augmented generation

    are normalized to the same representation.
    """
    concept = concept.lower().strip()

    # Normalize hyphenated expressions.
    concept = concept.replace("-", " ")

    # Collapse repeated whitespace.
    concept = re.sub(r"\s+", " ", concept)

    # Remove surrounding punctuation.
    concept = concept.strip(".,;:()[]{}\"'")

    return concept


def _is_valid_concept(concept: str) -> bool:
    """Return True when a normalized concept is suitable for indexing."""

    if not concept:
        return False

    if len(concept) <= 3:
        return False

    if concept in GENERIC_CONCEPTS:
        return False

    words = concept.split()

    # Very long noun phrases tend to be fragments rather than concepts.
    if len(words) > 5:
        return False

    # Ignore purely numeric expressions.
    if all(word.replace(".", "").isdigit() for word in words):
        return False

    return True


# ---------------------------------------------------------------------
# Concept extraction
# ---------------------------------------------------------------------

def extract_concepts(
    text: str,
    top_n: int = 15,
) -> List[str]:
    """
    Extract meaningful research concepts from text.

    Concepts are derived from selected named entities and noun phrases.
    Person entities, generic research terminology, numeric expressions,
    and excessively long phrases are excluded.

    Concepts are ranked primarily by frequency.
    """

    if not text or not text.strip():
        return []

    nlp = _get_nlp()

    # Limit NLP processing to keep query-time concept extraction fast.
    doc = nlp(_strip_citations(text)[:5000])

    concept_counts: Dict[str, int] = {}

    # -----------------------------------------------------------------
    # Identify PERSON spans
    # -----------------------------------------------------------------

    # PERSON entities are excluded from research concepts. Their token
    # positions are stored so the same names cannot re-enter through
    # spaCy's noun-chunk extraction.
    person_token_indexes: Set[int] = set()

    '''for ent in doc.ents:
        if ent.label_ == "PERSON":
            person_token_indexes.update(token.i for token in ent)'''
    for ent in doc.ents:
        if ent.label_ not in ALLOWED_ENTITY_TYPES:
            continue

        if ent.label_ in {"ORG", "NORP"} and _looks_like_person_name(ent.text):
            continue

        concept = normalize_concept(ent.text)

        if not _is_valid_concept(concept):
            continue

        concept_counts[concept] = concept_counts.get(concept, 0) + 1

    # -----------------------------------------------------------------
    # Named entities
    # -----------------------------------------------------------------

    for ent in doc.ents:
        if ent.label_ not in ALLOWED_ENTITY_TYPES:
            continue

        concept = normalize_concept(ent.text)

        if not _is_valid_concept(concept):
            continue

        concept_counts[concept] = concept_counts.get(concept, 0) + 1

    # -----------------------------------------------------------------
    # Noun phrases
    # -----------------------------------------------------------------

    for chunk in doc.noun_chunks:

        # Prevent author/person names from being reintroduced through
        # noun chunks after PERSON entities have already been filtered.
        if any(token.i in person_token_indexes for token in chunk):
            continue

        useful_tokens = []

        for token in chunk:

            if token.is_punct:
                continue

            # Remove most stop words while retaining meaningful
            # nouns, proper nouns, and adjectives.
            if token.is_stop and token.pos_ not in {
                "NOUN",
                "PROPN",
                "ADJ",
            }:
                continue

            useful_tokens.append(token.text)

        phrase = normalize_concept(" ".join(useful_tokens))

        if not _is_valid_concept(phrase):
            continue

        concept_counts[phrase] = concept_counts.get(phrase, 0) + 1

    # -----------------------------------------------------------------
    # Ranking
    # -----------------------------------------------------------------

    # Frequency is the primary ranking signal. Phrase length is used
    # only as a deterministic secondary tie-breaker.
    ranked = sorted(
        concept_counts.items(),
        key=lambda item: (item[1], len(item[0])),
        reverse=True,
    )

    return [
        concept
        for concept, _ in ranked[:top_n]
    ]


# ---------------------------------------------------------------------
# Document-level concept extraction
# ---------------------------------------------------------------------

def extract_concepts_from_chunks(
    chunks: List[Dict],
) -> Dict[str, List[str]]:
    """
    Extract concepts independently for each document represented
    in the retrieved chunk set.

    Expected chunk fields:
        filename
        text

    Returns:
        Mapping of filename to extracted concepts.
    """

    document_texts: Dict[str, str] = {}

    for chunk in chunks:
        filename = chunk.get("filename")
        text = chunk.get("text", "")

        if not filename or not text:
            continue

        document_texts[filename] = (
            f"{document_texts.get(filename, '')} {text}"
        ).strip()

    return {
        filename: extract_concepts(text)
        for filename, text in document_texts.items()
    }


# ---------------------------------------------------------------------
# Cross-document concepts
# ---------------------------------------------------------------------

def find_shared_concepts(
    doc_concepts: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    """
    Find normalized concepts occurring in at least two documents.

    Returns:
        Mapping of shared concept to the documents in which it occurs.
    """

    concept_documents: Dict[str, Set[str]] = {}

    for document, concepts in doc_concepts.items():

        for concept in concepts:
            normalized = normalize_concept(concept)

            if not _is_valid_concept(normalized):
                continue

            concept_documents.setdefault(
                normalized,
                set(),
            ).add(document)

    shared = {
        concept: sorted(documents)
        for concept, documents in concept_documents.items()
        if len(documents) >= 2
    }

    # Concepts shared across the largest number of documents appear
    # first. Phrase length provides deterministic ordering for ties.
    return dict(
        sorted(
            shared.items(),
            key=lambda item: (
                len(item[1]),
                len(item[0]),
            ),
            reverse=True,
        )
    )