#!/usr/bin/env python3
"""Memory retrieval for memeval-style cases.

Reads one case {"events": [...], "request": {...}} and writes a JSON array
of up to 10 evidence ids, ranked best first, or [] when nothing supports
the query. Stdlib only; no network; deterministic.

Method: eligibility filter from the gold rule (own, active, unresolved,
not pinned, not an open question, in-scope), then BM25 over the event
content plus a boosted canonical-name/aliases field, with Porter stemming
and Damerau distance-1 typo tolerance. A best-score threshold decides the
empty result.
"""
import json
import math
import os
import re
import sys

WORD_RE = re.compile(r"[a-z0-9]+")
THRESHOLD = 3.0

STOP = frozenset(
    "a an the and or of to in on for is are was were be been do does did "
    "what which who whom whose when where why how should would could can "
    "may might i you he she it we they me him her us them my your his its "
    "our their this that these those there here not no yes if then than so "
    "as at by with from about into over after before between through during "
    "please tell give show find get know any m s t d ll re ve".split()
)


# --- Porter stemmer (classic algorithm, short form) ---
def _cons(word, i):
    c = word[i]
    if c in "aeiou":
        return False
    if c == "y":
        return i == 0 or not _cons(word, i - 1)
    return True


def _measure(word):
    n = 0
    i = 0
    L = len(word)
    while i < L and _cons(word, i):
        i += 1
    while i < L:
        while i < L and not _cons(word, i):
            i += 1
        if i >= L:
            break
        n += 1
        while i < L and _cons(word, i):
            i += 1
    return n


def _vowel_in(word):
    return any(not _cons(word, i) for i in range(len(word)))


def _doublec(word):
    return len(word) >= 2 and word[-1] == word[-2] and _cons(word, len(word) - 1)


def _cvc(word):
    return (
        len(word) >= 3
        and _cons(word, len(word) - 3)
        and not _cons(word, len(word) - 2)
        and _cons(word, len(word) - 1)
        and word[-1] not in "wxy"
    )


def stem(word):
    if len(word) <= 2:
        return word
    # Step 1a: plurals
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]
    # Step 1b: -eed, -ed, -ing
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            word = word[:-1]
    elif word.endswith("ed") and _vowel_in(word[:-2]):
        word = word[:-2]
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _doublec(word):
            word = word[:-1]
        elif _measure(word) == 1 and _cvc(word):
            word += "e"
    elif word.endswith("ing") and _vowel_in(word[:-3]):
        word = word[:-3]
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _doublec(word):
            word = word[:-1]
        elif _measure(word) == 1 and _cvc(word):
            word += "e"
    # Step 1c: -y -> -i
    if word.endswith("y") and _vowel_in(word[:-1]):
        word = word[:-1] + "i"
    # Step 2: derivational suffixes
    step2 = (
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
        ("anci", "ance"), ("izer", "ize"), ("bli", "ble"),
        ("alli", "al"), ("entli", "ent"), ("eli", "e"),
        ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
        ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
        ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
        ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
    )
    for suf, rep in step2:
        if word.endswith(suf):
            stem0 = word[: -len(suf)]
            if _measure(stem0) > 0:
                word = stem0 + rep
            break
    # Step 3
    step3 = (
        ("icate", "ic"), ("ative", ""), ("alize", "al"),
        ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
    )
    for suf, rep in step3:
        if word.endswith(suf):
            stem0 = word[: -len(suf)]
            if _measure(stem0) > 0:
                word = stem0 + rep
            break
    # Step 4
    step4 = (
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
        "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
        "ous", "ive", "ize",
    )
    for suf in step4:
        if word.endswith(suf):
            stem0 = word[: -len(suf)]
            if _measure(stem0) > 1:
                if suf == "ion" and stem0 and stem0[-1] in "st":
                    word = stem0
                elif suf != "ion":
                    word = stem0
            break
    # Step 5a: final -e
    if word.endswith("e"):
        stem0 = word[:-1]
        if _measure(stem0) > 1 or (_measure(stem0) == 1 and not _cvc(stem0)):
            word = stem0
    # Step 5b: double consonant
    if _measure(word) > 1 and _doublec(word) and word.endswith("l"):
        word = word[:-1]
    return word


def tokens(text):
    return [stem(t) for t in WORD_RE.findall((text or "").lower())]


def eligible(event, request):
    a = event.get("attributes") or {}
    if event.get("owner") != request.get("user"):
        return False
    if a.get("pinned"):
        return False
    if a.get("superseded_by"):
        return False
    if (a.get("epistemic_status") or "active") in ("superseded", "archived"):
        return False
    if a.get("resolved_at"):
        return False
    if a.get("type") in ("open_question", "question"):
        return False
    scope = a.get("scope") or []
    if "user:universal" in scope:
        return False
    qscope = request.get("scope") or []
    if qscope and scope and not (set(scope) & set(qscope)):
        return False
    return True


def bm25(docs, qterms):
    """docs: list of token lists; qterms: dict term -> weight."""
    n = len(docs)
    if n == 0:
        return []
    df = {}
    lens = []
    for d in docs:
        lens.append(len(d))
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    avg = sum(lens) / n if n else 0.0
    k1, b = 1.2, 0.75
    idf = {}
    for t in qterms:
        d = df.get(t, 0)
        idf[t] = math.log(1.0 + (n - d + 0.5) / (d + 0.5))
    out = []
    for i, d in enumerate(docs):
        tf = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        dl = lens[i]
        norm = k1 * (1.0 - b + b * dl / avg) if avg else k1
        s = 0.0
        for t, w in qterms.items():
            c = tf.get(t, 0)
            if c:
                s += w * idf[t] * c * (k1 + 1.0) / (c + norm)
        out.append(s)
    return out


def damerau1(a, b):
    """True if a and b differ by one insertion, deletion, substitution,
    or adjacent transposition."""
    la, lb = len(a), len(b)
    if a == b:
        return True
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    # one deletion in b
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def expand_terms(qterms, vocab, fuzzy_w=0.5):
    """Exact stem matches at weight 1.0; a stemmed query term absent from
    the vocabulary may match Damerau-1 neighbours at weight fuzzy_w."""
    out = {}
    for t in qterms:
        if t in vocab:
            out[t] = out.get(t, 0.0) + 1.0
            continue
        # One-edit neighbours of short words are mostly coincidence
        # (mango/mongo, component/composition); trust a neighbour only
        # when both stems are at least 7 characters, or when one is a
        # prefix of the other with at least 5 characters (a truncation,
        # such as mongod for mongodb).
        for v in sorted(vocab):
            if abs(len(v) - len(t)) > 1 or not damerau1(t, v):
                continue
            long_enough = len(t) >= 7 and len(v) >= 7
            truncation = min(len(t), len(v)) >= 5 and (
                t.startswith(v) or v.startswith(t)
            )
            if long_enough or truncation:
                out[v] = out.get(v, 0.0) + fuzzy_w
    return out


def retrieve(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    query = (request.get("query") or "").strip()
    if not query:
        return []
    docs = [e for e in events if eligible(e, request)]
    if not docs:
        return []
    qterms = [t for t in tokens(query) if t not in STOP and len(t) > 1]
    if not qterms:
        return []

    content_docs = []
    # Name parts: the canonical name and each alias as its own short
    # label. A query term matching a label exactly (or by one typo) is
    # strong evidence, so each label is scored on its own and the doc
    # takes its best label.
    name_parts = []  # (doc index, token list)
    for i, e in enumerate(docs):
        a = e.get("attributes") or {}
        if a.get("canonical_name"):
            name_parts.append((i, tokens(a["canonical_name"])))
        for al in a.get("aliases") or []:
            name_parts.append((i, tokens(al)))
    for i, e in enumerate(docs):
        content_docs.append(tokens(e.get("content")))

    vocab = set()
    for d in content_docs:
        vocab.update(d)
    for _, p in name_parts:
        vocab.update(p)
    q = expand_terms(qterms, vocab)
    q_name = expand_terms(qterms, vocab, fuzzy_w=1.0)
    if not q and not q_name:
        return []

    s_content = bm25(content_docs, q)
    part_scores = bm25([p for _, p in name_parts], q_name)
    s_name = [0.0] * len(docs)
    for (i, _), s in zip(name_parts, part_scores):
        if s > s_name[i]:
            s_name[i] = s
    scored = []
    for i, e in enumerate(docs):
        s = s_content[i] + 2.0 * s_name[i]
        scored.append((s, e.get("sequence", 0), e["id"]))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    if scored[0][0] < THRESHOLD:
        return []
    return [sid for _, _, sid in scored[:10]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
        if len(names) != 1:
            raise SystemExit("expected exactly one .in file in /input")
        in_path = os.path.join("/input", names[0])
        out_path = os.path.join("/output", names[0][:-3] + ".out")
        os.makedirs("/output", exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    result = retrieve(case)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv)
