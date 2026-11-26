---
name: crazy-writing-skills
description: "crazyWritingSkills: write, rewrite or review text using three pattern sets: Wikipedia's signs of AI writing (108 patterns), Google's XYZ formula (accomplished X as measured by Y by doing Z), and scientific paper writing rules (IMRaD, C-C-C, CARS, OCAR, ABT, MEAL, PEEL, Toulmin, Gopen-Swan). Use whenever the user asks to draft, edit, tighten, humanize, de-slop or check prose, says something sounds like AI or ChatGPT, or works on a paper, abstract, introduction, results, discussion, contribution list, rebuttal, thesis, proposal, report, README, resume, CV or cover letter, even if they don't name the skill. Also use when they mention crazyWritingSkills, the XYZ formula or AI writing signs."
---

# crazyWritingSkills

Write text that is specific, supported and easy to read. Three reference files hold the patterns, each with an ID to cite:

| File | IDs | Read it when |
|---|---|---|
| `references/ai-signs.md` | A1-A108 | Reviewing any prose, or checking a draft before returning it |
| `references/google-xyz.md` | X1-X10 | Resume or CV, contribution list, headline result, project update |
| `references/scientific-writing.md` | S1-S67 | Any part of a paper, thesis, proposal or technical report |

Read only the files the task needs.

## Why the patterns matter

Most AI signs are symptoms of one problem: a specific fact was replaced by a generic statement. Deleting "pivotal" from an empty sentence leaves an empty sentence. So repair meaning first (what is the fact, number, source or mechanism?) and wording second. If the fact is missing, ask for it or leave a visible placeholder. Inventing one is far worse than any style flaw.

The aim is better writing. The patterns can't prove who wrote a text, so don't promise that a rewrite will pass a detector, and don't use this skill to hide AI use where a venue, school or employer requires disclosure.

## Workflow

1. **Identify the job:** draft, rewrite or review. Note the document type, audience and venue. Venue rules beat everything here.
2. **Read the matching references.**
3. **Protect the content.** List the claims, numbers, citations and uncertainty in the source. These must survive unchanged. Don't strengthen or soften a claim while editing, and don't add facts.
4. **Set the structure** with one frame from the table below.
5. **Fix in this order,** because later passes are wasted on text that earlier ones cut:
   1. Evidence: unsupported, vague or invented claims (A1-A10, A44-A50, S45-S57)
   2. Structure: one point per paragraph, context before new (S1-S22)
   3. Sentences: subject near verb, old to new, stress at the end (S23-S31)
   4. Words: AI vocabulary, is/has avoidance, reflex parallelisms and triples (A11-A17)
   5. Formatting and leftovers: bold, emoji, lists, chatter, placeholders, leaked markup (A18-A43)
6. **Check.** Run the checker, then judge each hit yourself:
   ```bash
   python <this skill folder>/scripts/check_patterns.py draft.md
   ```
   It finds candidates and gives no verdict. Zero hits is not the goal. Most patterns (empty significance, missing warrants, zig-zag) can't be found by regex, so reread for those.
7. **Compare with step 3** and confirm nothing changed in meaning.

## Choose one frame

| Writing | Frame |
|---|---|
| Whole paper | IMRaD with C-C-C (S1, S3) |
| One-sentence story | ABT (S7) |
| Abstract | Four-sentence (S9) or C-C-C (S10); Nature format (S11) for general journals |
| Introduction | CARS with the gap funnel (S12, S13) |
| Contribution list | XYZ result form (X1-X4) with S14 |
| Results paragraph | Question, data, answer (S16) |
| Discussion | Findings, limits, how the field moves (S18) |
| Body paragraph | MEAL or PEEL (S19, S20) |
| Argument or rebuttal | Toulmin (S21), one comment at a time |
| Proposal | Heilmeier (S22) |
| Resume or CV bullet | XYZ (X1-X5) |

## When patterns conflict

The sources disagree in places. Use these defaults:

- **Technical words are fine in their technical sense.** "Robust" statistics, "significant" with a test, "associated with" for a correlation, "landscape" for terrain, "underscore" for `_`. A11 is about filler use.
- **Contrast is fine when it carries information.** "We train on CTX rather than HiRISE" is a design choice. A13-A15 target contrasts against something no reader believed.
- **Caveats:** keep one that limits a specific claim (S47, S54); cut one that warns in general (A29). "One site was tested, so transfer to other terrain is unknown" stays. "It is important to note that results may vary" goes.
- **Three items:** fine when there are three. Don't add or drop one to change the count.
- **Closing sentences:** a paragraph may end with the answer to its question (S3, S16). It shouldn't restate what it just said (A103) or add "highlighting the importance of..." (A6).
- **Repetition:** repeat the term (S35). Swapping synonyms is A108 and can look like a second concept.
- **Plain or formal:** formal means correct and literal. Prefer "used" to "utilized".
- **XYZ and honesty:** XYZ pushes toward wins. Report null and negative results too (S53), and claim cause only with evidence (X7).
- **"Here we show":** fine once, where the paper states its result.
- **Punctuation:** don't ban em dashes. Vary punctuation where it helps; avoid the formulaic spaced dash (A105).

## Output

**Draft or rewrite:** return the text first. Then list only what the user must act on: placeholders, claims that need a source, and any change that might affect meaning. Skip a pattern-by-pattern account unless asked. Keep the author's voice, and leave good sentences alone.

**Review:** use this layout, most serious first. Merge repeats of one pattern into one row.

```
Verdict: one or two sentences on what most needs fixing.

| Where | Pattern | Problem | Fix |
|---|---|---|---|
| para 2 | A6 | "-ing" tail claims an importance nothing supports | End the sentence at "12 sites." |

Missing evidence: claims needing a number or source.
Leave alone: hits that are fine, and why.
```

Report density honestly: one "crucial" is nothing; eight in a page is a pattern. Don't say a text is or isn't AI-written.

## Examples

**Scientific sentence**
Input: "Our robust framework significantly enhances hazard detection, underscoring its pivotal role in the evolving landscape of planetary exploration."
Output: "Our method raised hazard F1 from [baseline] to [value ± SD, n seeds] on [test set]." Ask for the numbers. Without them, say only what the method does.

**Resume bullet**
Input: "Responsible for improving the data pipeline."
Output: "Cut pipeline run time from [Y: before] to [Y: after] by [Z: what you changed]." Ask for the values and whether it was solo work.

**Contrast that should stay**
Input: "Labels come from the DEM rather than from manual annotation."
Output: unchanged. It tells the reader how the labels were made.

## Related skills

For evidence records, reporting guidelines or submission checks, use `scientific-writing`. For verifying references, use `citation-management`.
