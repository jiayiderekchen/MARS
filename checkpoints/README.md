# Checkpoints

This directory includes the corrected MARS checkpoint used for DJI 2024
checkpoint-level reproduction:

- checkpoint: `dji2024_seed123_ep130`
- training seed: `123`
- selected episode: `130`
- selector: frozen validation-only BMID
- test scenario: DJI 2024

The checkpoint is included so users can reproduce the reported checkpoint-level
DJI 2024 evaluation directly. From-scratch reinforcement-learning training is
stochastic and may produce different validation trajectories and selected
checkpoints.
