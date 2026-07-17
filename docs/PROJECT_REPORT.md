# Project report guidance

## Evaluation

Use a manually reviewed test folder and calculate:

- person-detection success rate
- body-region availability rate
- broad color-family accuracy
- per-region accuracy
- accepted-result accuracy
- unknown/rejection rate
- average processing time

Do not report model confidence as actual accuracy. Accuracy must be calculated by comparing predictions with manually verified ground truth.

## Suggested test categories

- normal front-facing
- side-facing
- sitting
- low light
- bright light
- blur
- crossed arms
- partial body
- similar foreground/background colors
- different clothing colors
