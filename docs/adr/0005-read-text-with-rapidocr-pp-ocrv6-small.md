---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [ocr, model-choice, contract]
---

# 0005. Read text with RapidOCR's PP-OCRv6 small, as a `text` field on `/infer`

## Context and problem

argus-lens's reconcile step checks the names and quoted strings a caption claims to read. A small VLM misreads text and
fills the gap with a plausible name. A Nobel diploma made out to Henri Becquerel came out as "an event for Professor
Henrik Bohr" (#5). Lens's transcription came from Florence-2 loaded in-process, or from a VQA model asked to transcribe.
That check can only be as good as the reading behind it (#5).

## Decision drivers

- The check has to fail when the text isn't in the image, so an engine that writes text that isn't there is ruled out
  (#6).
- CPU only, like the other images; nothing claims a GPU (#5).
- Existing `/infer` parsers must keep working (#5).

## Considered options

Run on CPU over 31 images with hand-checked text (69 phrases) (#6):

1. **RapidOCR, PP-OCRv6 small.** 48 phrases, 0.43 s median per image, no made-up text. Chosen (#6).
2. **RapidOCR, PP-OCRv6 medium.** 54 phrases, but 0.83 s, and worse on the Catalan names (#6).
3. **Florence-2 large and base.** 51 and 42 phrases. Ruled out for writing text that isn't there (#6).
4. **docTR** (29) and **EasyOCR** (26). Fewer phrases found (#6).
5. **TrOCR.** Skipped: it needs a separate detector. Tesseract wasn't installed on the test host (#6).

## Decision

- `argus-retina-ocr` runs RapidOCR 3.10.0 on ONNX Runtime, with the PP-OCRv6 small detector and recogniser and the
  direction classifier pinned by release URL and sha256 (#6).
- `POST /infer` answers one detection per line, in reading order, as `{"class": "text", "score", "box", "text"}`. Lines
  below `OCR_MIN_SCORE` (0.5) are dropped (#6). That floor is RapidOCR's own `text_score` default, the engine's
  recognition cut, not a verdict: it applies only to the OCR image's `text` lines, `/health` reports it as
  `min_score`, and a deployment can lower it. Callers apply their own stricter threshold on `score`; one that needs
  lines below the floor has to ask for a lower `OCR_MIN_SCORE`, since an empty answer can't tell "no text" from "text
  under the floor".
- The client is `argus_cortex.moderation.OcrClient`, and it compares without case, spaces or punctuation
  (argus-cortex#150, per #5).

## Consequences

- Good: lens can check text without loading Florence, and the model never invents a string (#5, #6).
- Bad: words sometimes run together ("enriBequerel"), large ornate text can go unread, and two facing pages interleave
  line by line, because reading order follows rows (#6).
- Bad: the server-side floor means a caller can't go below 0.5 per request. That is a threshold inside retina, an
  exception to ADR-0001's rule, kept as the engine's default (#6 compared models at it, not below it).

## When to revisit

Not recorded. A model that finds more phrases at a similar CPU time without making up text would be the trigger the
comparison in #6 implies. A caller that needs lines under 0.5 is the trigger to drop the floor to 0 and let
`OcrClient` threshold instead.

## Sources

- #5 (2026-11-16), the OCR proposal; #6, the image and the model comparison.
- argus-cortex#150, `OcrClient`.
