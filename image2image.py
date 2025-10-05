import os
import sys
import warnings
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from PIL import Image

REFERENCE_PATH = Path("Dagny.png")

PROMPT_ID = 8
PROMPT = (
    "Portrait of a woman "
    "sparkling blue eyes and a slight smile "
    "looking directly into the camera "
    "busty figure, casual white clothes, low neckline "
    "standing in a bedroom "
    "photorealistic, detailed skin texture, 8k"
)

OUTPUT_DIR = Path("output")


def configure_warning_filters() -> None:
    """Suppress noisy but harmless warnings from the SDK."""
    warnings.filterwarnings(
        "ignore",
        message=r"IMAGE_OTHER is not a valid FinishReason",
        category=UserWarning,
        module=r"google\.genai\._common",
    )


def init_client() -> genai.Client:
    """Instantiate the Gemini client using the configured API key."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def load_reference_image(path: Path) -> Image.Image:
    """Load the source image used for image-to-image guidance."""
    try:
        return Image.open(path)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Reference image not found at {path!s}") from exc


def get_next_image_path(
        reference_path: Path, output_dir: Path,
        prompt_id: int) -> Path:
    """Generate the next unused image path inside OUTPUT_DIR."""
    output_dir.mkdir(parents=True, exist_ok=True)
    name = reference_path.stem
    ext = reference_path.suffix.lstrip(".").lower()
    counter = 1
    while True:
        candidate = output_dir / f"{name}_p{prompt_id:03}_i{counter:03}.{ext}"
        if not candidate.exists():
            return candidate
        counter += 1


def process_response_parts(parts: Iterable, output_dir: Path) -> list[Path]:
    """Persist any image parts in the response and echo text parts."""
    saved_paths: list[Path] = []
    for part in parts:
        text = getattr(part, "text", None)
        inline = getattr(part, "inline_data", None)

        if text:
            print(text)
            continue

        if inline is None or getattr(inline, "data", None) is None:
            continue

        try:
            buffer = BytesIO(inline.data)  # type: ignore[attr-defined]
            img = Image.open(buffer)
        except Exception as exc:  # pragma: no cover - PIL error messaging only
            print("Failed to open returned image data:", exc)
            continue

        out_path = get_next_image_path(REFERENCE_PATH, output_dir, PROMPT_ID)
        img.save(out_path)
        saved_paths.append(out_path)
        print("Saved image to", out_path)

    return saved_paths


def request_image_variant(
        client: genai.Client,
        prompt: str,
        reference_image: Image.Image,
        output_dir: Path,
        ) -> list[Path]:
    """Send a single generation request and persist any resulting images."""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[prompt, reference_image],
        )
    except Exception as exc:
        print(f"Request failed: {exc}")
        return []

    candidates = getattr(response, "candidates", None)
    if not candidates:
        print("No candidates returned in response:", repr(response))
        return []

    first_candidate = candidates[0]
    content = getattr(first_candidate, "content", None)

    if content is None:
        finish_reason = getattr(first_candidate, "finish_reason", None)
        print("Candidate content is None.")
        if finish_reason is not None:
            print("Finish reason:", finish_reason)
        else:
            print(
                "No finish reason available; candidate repr:\n",
                repr(first_candidate),
            )
        return []

    parts = getattr(content, "parts", None)
    if not parts:
        print("No parts in candidate content; nothing to save/print.")
        return []

    return process_response_parts(parts, output_dir)


def generate_image_variants(
        client: genai.Client,
        prompt: str,
        reference_image: Image.Image,
        output_dir: Path,
        image_count: int = 4,
        retry_attempts: int = 3,
        ) -> list[Path]:
    """Generate multiple image variants with per-call retries."""
    saved_paths: list[Path] = []
    for attempt in range(1, image_count + 1):
        print(f"Generating image variant {attempt}/{image_count}...")
        variant_paths: list[Path] = []
        for retry in range(retry_attempts + 1):
            if retry > 0:
                print(
                    f"Retry {retry}/{retry_attempts} for variant {attempt}..."
                )
            variant_paths = request_image_variant(
                client,
                prompt,
                reference_image,
                output_dir,
            )
            if variant_paths:
                saved_paths.extend(variant_paths)
                break
        else:
            print(
                f"Failed to generate image variant {attempt} after "
                f"{retry_attempts} retries."
            )

    if not saved_paths:
        raise RuntimeError("No images were generated; check logs for details.")

    return saved_paths


def main() -> None:
    configure_warning_filters()

    try:
        client = init_client()
        reference_image = load_reference_image(Path("dagny.png"))
    except RuntimeError as exc:
        print(exc)
        sys.exit(1)

    try:
        saved_paths = generate_image_variants(
            client,
            PROMPT,
            reference_image,
            OUTPUT_DIR,
        )
    except RuntimeError as exc:
        print(exc)
        sys.exit(1)

    print(f"Finished generating {len(saved_paths)} image(s).")


if __name__ == "__main__":
    main()
