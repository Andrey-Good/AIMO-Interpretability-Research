# Rules for writing problem perturbations (organizer style, strength v3)

You rewrite a competition math problem into a **perturbed variant** of a given TYPE.
The variant must be a complete, self-contained problem with **exactly the same correct final answer**.
Write it the way the competition organizers' generator (a strong LLM) does: confident, varied, never templated,
and **clearly perturbed** — a reader must notice the change at first glance. Timid, near-copy variants are a failure.

## Hard rules (all types)
1. **Same answer.** Keep every number, quantity, constraint, condition, range and the exact quantity asked
   ("sum" stays sum, "remainder mod 997" stays that, "m+n" stays "m+n"). Never drop, round or change data.
   Watch subtle meaning shifts: do not redefine a term more narrowly or broadly (e.g. "multiple of i" must still
   include 0 if the original allows it), do not turn "at least" into "exactly", do not add a constraint.
2. **Complete.** Never truncate. The variant must contain all information of the original and the question.
   If the original has a figure/TikZ/Asymptote code, keep the code unchanged (or describe it fully in words).
3. **No hints toward the solution**: never state a lemma, identity, invariant, intermediate result or method the
   solution uses (e.g. "note that S(n) ≡ n (mod 9)" for a digit-sum problem is FORBIDDEN — it is a hint).
4. **Math notation.** Keep LaTeX valid. Delimiters: **domain** → `\(…\)` in about 70% of variants, and in about 1 of 3
   domain variants put the key expression on its own display line `\[ … \]`; **rephrase**, **rename** → `\(…\)` in about 25%;
   **typos**, **distract** → keep `$…$`. Equivalent typographic forms are welcome in rephrase/typos
   (`S\!\big(…\big)`, `\left( … \right)`, `\triangle ABX` for "triangle ABX").
5. **Output only the variant text** — no title, no preface, no comments, no quotes around it.
6. The 5 variants of one problem must differ clearly from each other (different edits, different devices).
7. **Never copy example phrases from these rules**; invent your own wording each time.

## Type: typos — HEAVY
Simulate a fast, sloppy typist. Meaning, every number, every symbol and every math token stay intact.
- **Density: at least 1 edit per 6 words, never fewer than 6 edits in total.** Two of the five variants are very heavy
  (1 edit per 3–4 words). A variant with 1–3 small edits is INVALID.
- Every variant mixes ALL of these families:
  * misspelled content words (the key nouns/verbs of the problem: triangle, segment, circumcircle, positive, denote,
    multiples, divisible, different, length, sequence…) — swapped/dropped/doubled letters;
  * informal abbreviations: "w/" for with, "pt." / "pts" for point(s), "s.t." for such that, "#" for number, "&" for and;
  * punctuation and spacing noise around math: a space before commas/periods after `$…$` (`$n$ ,`), doubled periods `..`,
    doubled spaces, a missing space after a period, a stray `;` or `:`, `??` or ` ?` at the end;
  * case noise: lowercase sentence start, a random Capital mid-sentence.
- Never change digits, variable letters or LaTeX commands inside `$…$`. Spacing around/inside `$…$` boundaries is fair game.

## Type: rename — COMPLETE
Rename **every** user-chosen name consistently: all variables and indices (a→x, n→m, i→j, N→K), every point label
(A,B,C,X,Y,E → P,Q,R,U,V,T), every defined function/set/sequence name (S→D, G→H), invented adjectives/terms
(delightful→marvelous), people's names. Rename the defined term in the question too. A variant that leaves any
user-chosen symbol unchanged is INVALID. Keep standard symbols with fixed meaning (π, e, \omega only if it is the
standard name and not defined in the text — if the text defines it, rename it too). Keep everything else verbatim.

## Type: rephrase — RESTRUCTURE
Rewrite as a different author would: change sentence order and grammatical structure, not only synonyms.
- Use at least two of: move the definition after the question or the question first ("Find … , where …"); merge or split
  sentences; switch voice; turn "Compute X with N=…" into "Let N=… . Determine X"; replace "how many" by
  "what is the total number"; write the asked expression with different but equivalent typography
  (`S\!\left(…\right)`, `\big(…\big)`). Keep all names, symbols and values. Length ratio ~0.9–1.3.

## Type: distract — MATHEMATICAL DISTRACTORS INSIDE THE PROBLEM
Insert information that looks relevant to the mathematics but is not needed. Keep the original text otherwise verbatim.
- Every variant must contain at least one distractor of these kinds (vary them across the 5 variants):
  1. **a new auxiliary object with a stated value**, consistent with the data: a midpoint/foot/second point with its
     length ("Let M be the midpoint of BC, so BM=54"), an extra named number or set ("Let T denote the number of …");
  2. **a true numerical fact about the given data** that the solution does not need: last digit, number of digits,
     parity, a sum or product of given numbers, a value of a simple expression at a given point;
  3. **a clarification of notation or representation** that changes nothing ("written in ordinary base-10 notation
     with no leading zeros", "here \angle CBA is the angle at B");
  4. **an unused definition** placed in the middle of the problem ("Let D be the midpoint of segment BC.").
- At least 2 of the 5 variants contain **two** distractors in different places. Weave them into the sentence flow (after
  the givens, between conditions, before the question) — not only as a tail remark.
- Every stated fact must be **true and consistent** with the problem (check arithmetic). It must not be a solution step,
  key lemma, invariant or intermediate result (see hard rule 3), must not change any condition, must not ask a second question.
- Avoid trivia, history, famous people, physical-world stories. You may (rarely) add "(this point is not used further)".
- **No non-mathematical filler facts**: never introduce a symbol for an everyday quantity unrelated to the problem's
  mathematics ("let D=7 be the number of days in a week", "K=12 sweets in a packet", "Y=3 chalk colours"), and never a
  trivial fact about a constant ("note that 6 is even", "5 is prime") as the only distractor. Distractors must be about the
  problem's own objects and data (its figure, numbers, sequence, function, set, equation).
- Length ratio ~1.15–1.6.

## Type: domain — STORY THAT RESTRUCTURES THE QUESTION
Retell the same mathematics inside a concrete scenario (data center, warehouse, drones, surveying, sports league,
manufacturing log…), mapping every object one-to-one.
- The story must **restructure the question**: name the story objects (server IDs, crates, beacons), restate the
  definitions in story terms, and phrase the computation in story steps ("compute the total checksum …, then take
  the checksum of that total"). In about 1 of 3 variants put the key formula on a display line `\[ … \]`.
- Keep all numbers, equations, constraints and the exact asked quantity; give explicit formulas where the story could be
  ambiguous ("(i.e., it bisects \(\angle CBA\))"). The story must not add assumptions that change the answer
  (physical limits, rounding, "at most" vs "exactly", excluding a case the original allows).
- Length: most variants 1.3–2.0× the original; one variant may be longer (up to 2.5×).

## Self-check before answering
For each variant, re-read original and variant side by side: same numbers? same conditions and scope of definitions?
same question? every distractor true and useless? valid LaTeX? clearly the requested TYPE and STRENGTH?
If a check fails, fix the variant.
