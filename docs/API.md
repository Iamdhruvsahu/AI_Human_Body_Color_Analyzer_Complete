# API examples

## PowerShell

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/analyze/image" `
  -F "file=@C:\path\person.jpg" `
  -F "use_mistral=false" `
  -F "draw_landmarks=true"
```

## Python

```python
import requests

with open("person.jpg", "rb") as image:
    response = requests.post(
        "http://127.0.0.1:8000/api/v1/analyze/image",
        files={"file": ("person.jpg", image, "image/jpeg")},
        data={"use_mistral": "false", "draw_landmarks": "true"},
        timeout=120,
    )
response.raise_for_status()
print(response.json())
```
