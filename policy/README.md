# policy/

The policy side: data loading for the RoboCasa demos, DEM training (local or Slurm), evaluation, command formats and primitives.

- `scripted.py`: scripted baseline that reads simulator ground truth (the "perfect command" oracle). See `docs/testsets.md`.
- `testsets.py`: held-out test sets (look-alike distractors, held-out kitchens, unseen names). See `docs/testsets.md`.
