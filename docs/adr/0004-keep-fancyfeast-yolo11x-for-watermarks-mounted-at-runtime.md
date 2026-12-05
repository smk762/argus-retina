---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [watermark, model-choice, weights]
---

# 0004. Keep fancyfeast's YOLO11x as the watermark detector, mounted at runtime

## Context and problem

The suite's watermark detector, fancyfeast's YOLO11x, states no licence, so it can't be baked into a public image
(argus-cortex#88; [ADR-0003](0003-bake-in-only-weights-we-may-redistribute-pinned-by-sha256.md)). mnemic's YOLOv8s says
`license: cc-by-4.0` on its model card, which would allow baking it in with credit (argus-cortex#88, "Decided"). The
choice was to switch models, or ship the image without weights.

## Decision drivers

- Curator cuts away the box it receives, so the boxes have to be right, not only the yes or no (argus-cortex#88, trial
  result).
- "Try" meant comparing before switching: recall at curator's cutoff decides (argus-cortex#88, "Decided").
- mnemic's weights were trained on a Roboflow dataset whose licence hasn't been checked. CC-BY is the author's claim
  (argus-cortex#88).

## Considered options

1. **Keep YOLO11x and mount it at runtime.** Chosen after the trial (argus-cortex#88, 2026-11-16 trial result; #1).
2. **Switch to mnemic's YOLOv8s and bake it in.** Rejected. At curator's `min_conf` of 0.4 it caught 15 of 32
   watermarked images to YOLO11x's 28, and wrongly flagged 6 of 31 hand-cropped images to YOLO11x's 2. At a 0.2 cutoff
   it caught 24 but flagged 14. Only 4–5 of YOLO11x's 32 boxes had a matching mnemic box (argus-cortex#88).

## Decision

The watermark image ships without weights. The deployer mounts YOLO11x at `/models/watermark.pt`, and `make
watermark-weights` fetches it pinned to Space commit `9bb8f6a` and its sha256. Settings match cull's sidecar:
`WATERMARK_CONF` 0.2, `WATERMARK_IOU` 0.5, `WATERMARK_IMGSZ` 1024 (#2).

## Consequences

- Good: recall and box placement stay at what curator already relied on (argus-cortex#88).
- Bad: YOLO11x is about 10× slower on CPU than mnemic's model (a median of 1.04 s against 0.09 s per image), and the image
  is useless until the weights are mounted (argus-cortex#88; #2).
- Known limits of the trial: 32 images is a small sample, and the watermarked set was probably assembled with help from
  YOLO11x, which favours it. That doesn't explain mnemic's false alarms on the cropped images (argus-cortex#88).

## When to revisit

When a watermark model that may be redistributed matches YOLO11x's recall and boxes on a labelled sample at curator's
cutoff, or when YOLO11x gets a licence. A larger trial would also reopen it (argus-cortex#88, caveats).

## Sources

- argus-cortex#88, the 2026-11-16 comments "Decided" and "Watermark trial result".
- #1 (phase 1 checklist), #2 (the watermark image).
