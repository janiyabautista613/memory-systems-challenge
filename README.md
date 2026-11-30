# Memory Systems Challenge — memeval retrieval entry

A memory retrieval system for the [Memory Systems Challenge](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7) bounty: given one memeval case (`{"events": [...], "request": {...}}`), it returns the ranked evidence ids that support the query, or `[]` when nothing does.

## How it works

`main.py` (Python 3.13, standard library only, no network, deterministic) runs once per case:

1. **Eligibility filter, from the gold rule.** An event can be evidence only when it is the asking user's own, not pinned, not superseded or archived, not resolved, not an open question, not `user:universal` in scope, and sharing a domain with the query's scope (an event with no scope is in every scope). This alone removes about half of every case's events, including all pinned decisions and superseded facts.
2. **BM25 retrieval** over the eligible events, on two fields: the event content, and the canonical name plus aliases as separate short labels (each label scored on its own; the event takes its best label), which is what makes alias resolution work.
3. **Porter stemming** so plurals and verb forms match (`errors`/`error`, `patterns`/`pattern`, `typing`/`type`), and **Damerau distance-1 typo tolerance** — trusted only for stems of at least 7 characters, or for a truncation of at least 5 characters (`mongod` for `mongodb`). Short-word neighbours are mostly coincidence (`mango`/`mongo`, `component`/`composition`), so they are not matched.
4. **Empty-result threshold.** If the best-scoring event is below the threshold, the answer is `[]` (memeval's `empty_result_correct`). A blank query also returns `[]`.

## Local results

Scored against the kit's 77 public dev cases with the kit's own checker:

- **73/77 cases pass** (43/44 with evidence, 30/33 without)
- Worst single-case run: **0.05 s** (cap is 0.9 s)
- Output is byte-identical across repeated runs

For comparison, the kit's built-in baselines score 65/100 (`bm25`), 27 (`null`) and 25 (`recent`) on the hidden suite.

The four dev misses are boundary cases: two where a strong lexical match is not evidence under the gold rule, one where the query shares no words at all with its evidence ("Which city does the user live in?" vs "I moved to Lisbon in March."), and one single-term match that is indistinguishable from a passing evidence case.

## Run it

```sh
python3 main.py <case.in> <answer.out>
```

With no arguments it reads the single `.in` file in `/input` and writes `/output/<id>.out`, as the grader runs it.

## License

MIT

[![competition](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/competition.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
