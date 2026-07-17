# Architecture

## Direct processing path

1. FastAPI receives and validates an uploaded image.
2. OpenCV decodes it.
3. QualityService measures blur, brightness and resolution.
4. MediaPipe Pose detects body landmarks.
5. RegionService creates geometric masks for the head, torso, arms, hands, legs and feet.
6. ColorService erodes mask boundaries, normalizes lighting, filters unreliable pixels, performs MiniBatch K-Means and maps LAB colors to a named palette.
7. Confidence rules reject unavailable or weak regions.
8. AnnotationService creates the visual output.
9. ExplanationService creates a factual local description or optionally asks Mistral to rewrite structured measurements.
10. JSON and annotated image are saved and returned.

## Why Mistral does not inspect the image

The project uses deterministic computer vision for coordinates, masks and color values. Mistral receives only computed structured measurements. This prevents it from inventing exact RGB values, boundaries or unmeasured visual attributes.

## Accuracy limitations

Pose-based masks estimate regions; they are not exact semantic segmentation. Hands, feet, hair, side poses, crossed limbs and occlusions are harder. The pipeline intentionally returns uncertainty statuses.
