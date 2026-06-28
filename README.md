&#x20;---

title: DocuRead AI

emoji: 📄

colorFrom: purple

colorTo: orange

sdk: docker

app\_port: 7860

pinned: false

\---



\# DocuRead AI — Full Document OCR + Numeric OCR + LLM Correction

# DocuRead AI — OCR + LLM Document Intelligence

DocuRead AI is a deployed ML product that upgrades a basic MNIST digit recogniser into a full OCR workflow for real document images.

## Features

* Paragraph OCR using Tesseract
* Numeric OCR using a CNN trained on MNIST
* OpenCV preprocessing: resize, deskew, denoise, sharpen, threshold
* Confidence scores and low-confidence review flags
* Annotated proof image with word/digit bounding boxes
* Optional local Ollama correction for OCR cleanup
* FastAPI backend with browser UI

## Local run

```bash
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000

## Hugging Face Spaces deployment

Use a Docker Space. The included Dockerfile installs Tesseract and runs FastAPI on port 7860.

## Note on LLM correction

Ollama works locally. On Hugging Face, keep LLM correction OFF unless you connect an external LLM API.

