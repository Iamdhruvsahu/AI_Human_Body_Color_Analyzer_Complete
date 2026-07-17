# AI Human Body-Part and Color Analyzer

A training-free computer-vision project that accepts an image and directly produces:

- person and pose detection
- estimated body-region masks
- dominant and secondary colors
- RGB, HSV and LAB values
- annotated image
- structured JSON
- human-readable text explanation
- optional Mistral-generated polished explanation

## Important accuracy statement

No computer-vision system can guarantee 100% accuracy on arbitrary real-world images. This project improves reliability by validating blur, brightness, landmark visibility, mask size and color confidence. Uncertain regions return `unknown`, `not_visible` or `insufficient_pixels` rather than a fabricated result.

Best results:

- one clearly visible person
- front-facing or mildly angled pose
- full body inside the frame
- minimum 720p image
- normal white lighting
- limited blur and occlusion
- person covers at least 40% of image height

## Direct pipeline

Image upload → quality validation → MediaPipe pose → body-region masks → lighting normalization → LAB/HSV color analysis → confidence rules → annotated image + JSON + text explanation.

Mistral is optional and is used only to rewrite the already-computed structured result into natural language. The core image analysis works without an API key.

## Technology

- Python
- FastAPI
- OpenCV
- MediaPipe
- NumPy
- scikit-learn
- Mistral SDK (optional)
- HTML/CSS/JavaScript

## Windows setup

```powershell
cd human_body_color_analyzer
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
python run.py
```

Open:

- Application: http://127.0.0.1:8000
- Swagger API: http://127.0.0.1:8000/docs

Python 3.10 or 3.11 is recommended for the broadest MediaPipe compatibility.

## Optional Mistral

Edit `.env`:

```env
USE_MISTRAL=true
MISTRAL_API_KEY=your_key_here
MISTRAL_MODEL=mistral-small-latest
```

If the key is absent or the API call fails, the application automatically uses its local deterministic explanation generator.

## API

### Analyze image

`POST /api/v1/analyze/image`

Multipart fields:

- `file`: JPG, JPEG, PNG or WEBP
- `use_mistral`: true/false
- `draw_landmarks`: true/false

### Health

`GET /api/v1/health`

### Get result

`GET /api/v1/results/{analysis_id}`

### Download JSON

`GET /api/v1/results/{analysis_id}/json`

### Download annotated image

`GET /api/v1/results/{analysis_id}/annotated`

## Output statuses

- `detected`
- `unknown`
- `not_visible`
- `insufficient_pixels`
- `low_confidence`

## Body regions

- head
- torso
- left_upper_arm
- left_forearm
- right_upper_arm
- right_forearm
- left_hand
- right_hand
- left_thigh
- left_lower_leg
- right_thigh
- right_lower_leg
- left_foot
- right_foot

These are estimated from pose landmarks. They are not equivalent to a custom-trained semantic human-parsing model.

## Run tests

```powershell
pytest -q
```

## Privacy

The system does not perform face recognition, identity inference, age estimation, gender estimation or ethnicity classification.
