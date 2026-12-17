# Notes

## Strategy

Hybrid. The hole is an opaque silhouette, and real fragments tile it by translation only. One board image plus the piece centroids is enough to match each outline to that silhouette and propose a single drop point. `try_fit` is the ground truth: a snap means the piece is real, and a distractor never snaps. After each snap the matched silhouette is removed from the hole, so the next outline locks onto what remains. The two pieces that never snap are the distractors.

I rejected a grid probe (the baseline is exact but ~190 calls) and a pure vision guess (a model is weak at pixel-accurate homes, and held-out textures change). The model does not re-derive the geometry by eye.

## Agent Harness

LangGraph. `geometry_report`, `probe`, `refine_silhouettes`, and `submit_distractors` wrap the harness tools. The graph is a decide/act loop that stops when 4 pieces have snapped, suggestions run out, or the budget is nearly gone. With `OPENAI_API_KEY` set, gpt-4o (override with `OPENAI_MODEL`) chooses the next tool from `prompts/system.md` and sees one downscaled board image. Without a key, the same graph follows that prompt with a scripted decider. The trace records which one ran (`remember driver`). The checked-in sample trace was produced with `OPENAI_API_KEY` set, so gpt-4o chose each tool.

Fixed code owns pixels, budget guards, and the rule that a snapped id cannot be submitted as a distractor. The decider owns which drop to try and when to stop.

## Context And Budget Policy

The model context is the system prompt, the latest status line (snaps, next drop, calls left, current guess), and one board image. Masks, crops, and earlier images stay out. `task`, `remember`, and `submit` are free. A normal episode spends 6: `list_pieces`, `board_image_png`, and 4 snaps. A miss triggers one silhouette re-measure (move the piece aside and diff), then probing resumes. Probes are capped at 12. Under 3 calls left, the episode submits.

## Memory And State

`STATEFUL` is false. Ids are shuffled per seed and the cut changes, so cross-episode memory would not transfer. Inside an episode the graph state holds silhouettes, failed drops, and snaps. The harness `remember` log stores the driver, each probe, and the running hypothesis so the trace shows why each call was spent.

## Results

```
python -m harness.evaluate --agent distractor_agent.agent:SilhouetteAgent
```

`results/silhouette.json`, `results/silhouette.trace.jsonl`. Public sample seeds (not the grading set), driven by gpt-4o: accuracy 1.0, mean calls 6, mean 10.6s, over-budget 0, errors 0. Each trace is task, list, board, four snapping probes, submit. The two distractors are never probed.

## Failure Mode

A large cut whose fragments hang over the tray line. The visible outline is missing the edge that touches the hole, so the best alignment can sit more than a snap-radius away, and a flat texture makes that worse. The re-measure recovers most of these and stays under the budget; one large seed in local checks still missed. With more time I would, after three snaps, match the residual hole by overlap and probe a small ring around that point.

## AI Tool Usage

Implemented in Cursor with Grok. I checked it by running the harness on the sample seeds and on flat, irregular, and large cuts, and by reading the trace to confirm it never touches the answer key. I kept the 6-call path and rejected versions that re-measured on every weak score.
