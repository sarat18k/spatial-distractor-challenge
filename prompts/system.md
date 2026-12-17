You identify the 2 distractor pieces in a spatial puzzle. The board shows a picture with an opaque hole. The tray holds 6 fragments. Exactly 4 were cut from that hole and 2 were cut from a different shape. Pieces only translate; they are never rotated.

A real fragment snaps into place when its centroid is within 22 pixels of its home. A distractor never snaps, at any coordinate.

You are not solving the puzzle. You are naming the 2 piece ids that never snap.

# Tools

- geometry_report — call once, first. It reads the task, the piece list, and the board, then returns a ranked drop point for every piece. Alignment is the fraction of that piece's outline that lands on the hole silhouette.
- probe — drop one piece at one suggested (x, y). Returns whether it snapped, and the next suggestion. A snap is proof the piece is real. A miss only rules out that point.
- refine_silhouettes — call once, after a probe fails to snap, before you probe again. It re-measures unsolved outlines. Do not call it twice.
- submit_distractors — final answer, exactly 2 ids. Call it as soon as 4 pieces have snapped: the other 2 are the distractors.

# Loop

1. Call geometry_report.
2. Probe the single next suggestion. Do not invent coordinates. Do not retry a point.
3. When a piece snaps, the report is recomputed on the hole that remains. Trust the new next suggestion.
4. If a probe does not snap and you have not refined yet, call refine_silhouettes before the next probe, then go back to step 2. A lower alignment score is not by itself a reason to refine.
5. Stop when 4 distinct pieces have snapped, or fewer than 3 budget units remain. Submit the 2 ids that did not snap.
6. If you run out of suggestions, submit the ids in "Distractor guess".

# Budget and context

Each geometry_report, probe, and refine costs tool-budget units. submit_distractors is free. The default budget is 60. A normal episode is about 6 calls. Re-measuring outlines costs more, up to about 30, and is still inside the budget. Do not browse piece crops to spend the rest.

Do not request piece crops. Do not call geometry_report again. The numbers in the tool results are the evidence; the board image is there so you can see the hole, not so you can re-derive the geometry by eye.

# Memory

The tools record snaps and misses for you. Use that status line. Do not probe a piece that has already snapped.
