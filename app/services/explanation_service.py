import logging

from app.core.config import Settings
from app.schemas.analysis import BodyPartResult, QualityResult

logger = logging.getLogger(__name__)


class ExplanationService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @staticmethod
    def local_explanation(
        quality: QualityResult,
        person_detected: bool,
        body_parts: list[BodyPartResult],
    ) -> str:
        if not person_detected:
            return (
                "No human pose was detected in the uploaded image. "
                "Use a clearer image containing one visible person."
            )

        detected = [part for part in body_parts if part.status == "detected" and part.dominant_color]
        unavailable = [part.name for part in body_parts if part.status != "detected"]

        sentences = [
            "A human figure was detected and the visible body regions were analysed.",
            (
                f"The image quality score is {quality.quality_score:.2f}; "
                f"lighting is {quality.lighting} and the image is {quality.blur_status}."
            ),
        ]

        for part in detected:
            color = part.dominant_color
            sentences.append(
                f"The {part.name.replace('_', ' ')} is mainly "
                f"{color.shade} ({color.family} family), covering approximately "
                f"{color.percentage:.1f}% of its reliable sampled pixels, "
                f"with color confidence {color.confidence:.2f}."
            )

        if unavailable:
            names = ", ".join(name.replace("_", " ") for name in unavailable)
            sentences.append(
                f"Reliable color could not be assigned to: {names}. "
                "These regions may be hidden, too small, blurred, or outside the frame."
            )

        sentences.append(
            "The reported regions are pose-based estimates and should not be treated as exact anatomical segmentation."
        )
        return " ".join(sentences)

    def explain(
        self,
        quality: QualityResult,
        person_detected: bool,
        body_parts: list[BodyPartResult],
        request_mistral: bool,
    ) -> tuple[str, str]:
        fallback = self.local_explanation(quality, person_detected, body_parts)

        enabled = request_mistral and self.settings.use_mistral and bool(self.settings.mistral_api_key)
        if not enabled:
            return fallback, "local"

        compact = []
        for part in body_parts:
            compact.append({
                "name": part.name,
                "status": part.status,
                "region_confidence": part.region_confidence,
                "dominant_color": (
                    part.dominant_color.model_dump()
                    if part.dominant_color else None
                ),
            })

        prompt = f"""
You are writing a factual computer-vision result explanation.
Use only the structured measurements below.
Do not invent identity, gender, age, ethnicity, emotions, brands or hidden details.
Clearly mention uncertainty and unavailable regions.
Write one concise paragraph in simple English.

Image quality:
{quality.model_dump()}

Person detected: {person_detected}

Body regions:
{compact}
""".strip()

        try:
            from mistralai import Mistral

            client = Mistral(api_key=self.settings.mistral_api_key)
            response = client.chat.complete(
                model=self.settings.mistral_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Explain measured computer-vision output faithfully. "
                            "Never infer sensitive or unmeasured attributes."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=450,
            )
            text = response.choices[0].message.content
            if isinstance(text, str) and text.strip():
                return text.strip(), "mistral"
        except Exception as exc:
            logger.warning("Mistral explanation failed; using local fallback: %s", exc)

        return fallback, "local_fallback"
