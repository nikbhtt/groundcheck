# groundcheck

[![CI](https://github.com/nikbhtt/groundcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/groundcheck/actions/workflows/ci.yml)

Check every sentence of an LLM answer against the passages it cites, and flag the claims the sources don't back.

RAG chatbots and support assistants usually show citations, but a citation is only a promise. The model can cite the refund policy and still say "60 days" when the policy says 30, say "refundable" where the source says "not refundable", or cite the SLA page for a price that sits on the pricing page. `groundcheck` catches these before the answer reaches a customer, or in CI before a prompt or model change ships.

It runs offline with no model download and no API key, and the same input always gives the same result. So it's cheap enough to run on every answer in an eval set or as a guard in production, and its findings are easy to explain to a reviewer.

## What it checks

For each sentence that makes a claim, using only the passages that sentence cites:

| Verdict | Meaning | Severity |
| --- | --- | --- |
| `supported` | the key words, every figure and every name appear in the cited passage | - |
| `partial` | most of it matches but some words or a name are missing | low |
| `uncited` | no citation; it says which source would back it, if any | low, or medium if nothing backs it |
| `wrong-citation` | the cited passage doesn't back it but another provided passage does | medium |
| `bad-citation` | cites a source id that wasn't provided | medium |
| `unsupported` | nothing in the cited passage backs it | medium |
| `number-mismatch` | a figure (price, %, days, count) is not in the cited passage | high |
| `contradicted` | the matching passage clause says the opposite (`not`, `no`, `never`, `n't`) | high |

Greetings, questions and lead-ins like "Here is what I found:" are skipped, not counted.

Each answer gets two scores:

- **Faithfulness**: the share of claims that some provided passage backs, cited or not. Partial counts as half.
- **Citation accuracy**: the share of claims backed by the passages they actually cite.

## How it works

1. **Sentences and citations.** The answer is split line by line, so bullets and numbered steps become sentences. Abbreviations (`e.g.`, `Inc.`), decimals and a citation written after the full stop (`...30 days. [2]`) stay with the right sentence. Markers like `[1]`, `[1, 2]`, `[1-3]`, `[S2]` and `[doc4]` are read. Ids you supply, such as `[pricing-page]`, are read too. Brackets like `[sic]` are left alone.
2. **Evidence window.** Each cited passage is split into sentences. The checker tries every window of one or two sentences and keeps the window that covers the most of the claim's content words. Content words are lower-cased and lightly stemmed, with stopwords removed.
3. **Figures.** Numbers are normalised before they're compared: `$1,200`, `₹2 lakh`, `12%`, `1.5 million` and `thirty days` all work. A percentage never matches a money amount.
4. **Names.** Capitalised names and acronyms in the claim (`Parquet`, `SOC`, `Singapore`) must appear in the cited passage.
5. **Negation.** Negation is compared on the clause that shares the most words with the claim. So "not refundable, but you can cancel at any time" does not contradict a claim about cancelling.
6. **Re-attribution.** When a claim fails against its own citations, every other passage is tried alone. If one backs the claim, the finding becomes `wrong-citation` or `uncited` and names that source.

## Install and run

```bash
pip install -e ".[dev]"
groundcheck check examples/answers.jsonl --md report.md --json report.json
```

```
support-0413: faithfulness 29%, citation accuracy 0%, 7 claims
  [      NUMBER] #1 cites 1: Annual plans can be refunded in full within 60 days of purchase.
                 figure(s) not in the cited passage: 60
  [CONTRADICTED] #2 cites 1: Monthly plans are refundable on request.
                 the closest passage says the opposite (one side is negated)
  [  WRONG CITE] #3 cites 3: The Business plan costs $24 per user per month and includes SAML single sign-on.
                 cited 3 does not back it; 2 does
  [     UNCITED] #4 cites -: Credits must be requested within 15 days of the end of the affected month.
                 no citation; 3 would back it
  [      NUMBER] #5 cites 4: Backups are kept for 90 days in the Singapore region.
                 figure(s) not in the cited passage: 90; names not found: Singapore
  [CONTRADICTED] #6 cites 3: The Team plan includes a 99.9% uptime SLA.
                 the closest passage says the opposite (one side is negated)
  [    BAD CITE] #7 cites 5: Larkfield is SOC 2 Type II certified.
                 cites source(s) that were not provided: 5; no provided passage backs it
```

The examples are synthetic help-centre articles for a made-up SaaS product. They include one grounded answer, one answer with seven planted errors, and one partly grounded answer.

### Input

A single `.json` record, a JSON array of records, or `.jsonl` with one record per line:

```json
{
  "id": "support-0412",
  "question": "Can I get a refund on the annual plan?",
  "answer": "Annual plans can be refunded in full within 30 days of purchase [1].",
  "sources": [{"id": "1", "title": "Refund policy", "text": "Annual plans can be refunded in full within 30 days of purchase. ..."}]
}
```

`sources` can also be an object: `{"1": "text"}` or `{"1": {"title": "...", "text": "..."}}`.

### Gate options

| Option | Default | Effect |
| --- | --- | --- |
| `--min-faithfulness` | 0.8 | fail if any answer scores below this |
| `--min-citation-accuracy` | 0 (off) | fail if any answer's citation accuracy is below this |
| `--fail-on` | high | fail on any finding at this severity or worse (`low`, `medium`, `high`, `never`) |
| `--support` | 0.6 | share of a claim's key words that must appear in the evidence |
| `--md`, `--json` | | write a Markdown or full JSON report |

Exit codes: `0` pass, `1` gate failed, `2` bad input.

### Python

```python
from groundcheck import check_answer

result = check_answer(answer_text, sources)
if result.worst_severity == "high":
    ...  # hold the answer for review, or regenerate with the findings as feedback
for claim in result.claims:
    print(claim.verdict, claim.text, claim.reason, claim.evidence)
```

## Limits

- It's lexical. A heavy paraphrase with different words ("retained" for "kept") can drop to `partial`. Treat `partial` as "needs a look", not "wrong". Raise or lower `--support` to tune this.
- A figure counts as present if it appears anywhere in the cited passage. The checker doesn't know which condition the figure belongs to, so "$15 billed annually" passes when the passage says "$15 billed monthly". That needs a model-based check, which can sit on top of this one.
- Negation covers explicit words (`not`, `no`, `never`, `without`, `n't`), not antonyms like "excluded" against "included".
- It checks claims against the passages you give it. It doesn't check whether those passages are true or current.

## Tests

```bash
pytest -q
```

There are 26 tests. They cover sentence and citation parsing, number normalisation, every verdict, clause-level negation, stemming, source formats, the CLI gate and its exit codes. CI runs them on Python 3.10 and 3.12. It then checks the grounded example passes and the batch with planted errors fails, and puts the Markdown report in the job summary.

## License

MIT
