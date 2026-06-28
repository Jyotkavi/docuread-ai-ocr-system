# Deployment Guide — Hugging Face Spaces

## 1. Create Space
1. Go to Hugging Face > Spaces > Create new Space.
2. Name: `docuread-ai-ocr`.
3. SDK: `Docker`.
4. Visibility: Public.
5. Create Space.

## 2. Upload files
Upload everything in this folder:
- `app.py`
- `main.py`
- `requirements.txt`
- `Dockerfile`
- `mnist_model.h5`
- `static/index.html`
- `README.md`

## 3. Wait for build
The build installs Python dependencies and Tesseract OCR. After success, Hugging Face gives a public URL like:

`https://<username>-docuread-ai-ocr.hf.space`

## 4. Test before submission
- Open the public link in incognito.
- Upload a clean document image.
- Run Paragraph OCR with LLM correction OFF.
- Try Numeric OCR on a cropped digit image.

## Important limitation
Local Ollama is not available inside the deployed Hugging Face Space by default. The app still works as OCR; LLM correction is optional and local.
