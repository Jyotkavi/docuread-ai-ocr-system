"""
app.py — DocuRead AI
Full document OCR + numeric OCR + optional LLM correction.

Run:
    uvicorn app:app --reload

Important:
    This needs Tesseract OCR installed on your system.
"""

import base64
import io
import re
from typing import List, Optional, Dict, Any

import cv2
import numpy as np
import pytesseract
import requests
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    import tensorflow as tf
except Exception:
    tf = None

try:
    from num2words import num2words
except Exception:
    num2words = None


app = FastAPI(title="DocuRead AI — Full OCR System", version="3.0")

# Optional MNIST model for numeric OCR mode
mnist_model = None
if tf is not None:
    try:
        mnist_model = tf.keras.models.load_model("mnist_model.h5")
    except Exception:
        mnist_model = None


class DocumentOCRRequest(BaseModel):
    image_base64: str
    language: str = "eng"
    psm: int = Field(default=6, description="Tesseract page segmentation mode")
    preprocess: str = Field(default="auto", description="auto | clean | threshold | original")
    use_llm: bool = False
    llm_provider: str = "ollama"
    llm_model: str = "llama3.2:3b"


class WordBox(BaseModel):
    text: str
    confidence: float
    bbox: List[int]
    line_num: int
    block_num: int


class DocumentOCRResponse(BaseModel):
    raw_text: str
    corrected_text: Optional[str]
    average_confidence: float
    low_confidence_words: List[WordBox]
    words: List[WordBox]
    lines: List[str]
    word_count: int
    line_count: int
    annotated_image: str
    preprocessing_used: str
    llm_used: bool
    warnings: List[str]


class NumericOCRRequest(BaseModel):
    image_base64: str
    low_conf_threshold: float = 55


class DigitBox(BaseModel):
    digit: int
    confidence: float
    bbox: List[int]
    top3: List[Dict[str, float]]


class NumericOCRResponse(BaseModel):
    full_number: str
    in_words: str
    digits: List[DigitBox]
    digit_count: int
    average_confidence: float
    low_confidence_digits: List[DigitBox]
    annotated_image: str
    warnings: List[str]


def _strip_data_url(b64: str) -> str:
    return b64.split(",", 1)[1] if "," in b64 else b64


def decode_image_to_bgr(image_base64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(_strip_data_url(image_base64))
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("OpenCV could not decode the image")
        return img
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Image decode error: {exc}")


def encode_bgr_to_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


def resize_for_ocr(img_bgr: np.ndarray, max_width: int = 2800, min_width: int = 1800) -> np.ndarray:
    """
    Resize for OCR.
    - If screenshots are too small, upscale them so tiny text becomes readable.
    - If photos are huge, downscale them to keep inference fast.
    """
    h, w = img_bgr.shape[:2]
    if w < min_width:
        scale = min_width / max(1, w)
        return cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    if w > max_width:
        scale = max_width / w
        return cv2.resize(img_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return img_bgr


def deskew(gray: np.ndarray) -> np.ndarray:
    # Deskew using minimum-area rectangle of foreground pixels
    inv = cv2.bitwise_not(gray)
    coords = np.column_stack(np.where(inv > 0))
    if len(coords) < 100:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.3 or abs(angle) > 15:
        return gray
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_document(img_bgr: np.ndarray, mode: str) -> tuple[np.ndarray, str]:
    img_bgr = resize_for_ocr(img_bgr)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mode == "original":
        return img_bgr, "original_upscaled"

    gray = deskew(gray)

    # CLAHE improves low-contrast slide screenshots and phone photos.
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    if mode == "threshold":
        out = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 35, 11
        )
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), "upscale_clahe_adaptive_threshold"

    # clean/auto: denoise + sharpen. This is usually better for screenshots than hard thresholding.
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 8, 7, 21)
    blur = cv2.GaussianBlur(denoised, (0, 0), 2)
    sharp = cv2.addWeighted(denoised, 1.7, blur, -0.7, 0)

    if mode == "clean":
        return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR), "upscale_clahe_denoise_sharpen"

    # auto default returns clean image; document_ocr will try threshold/original too and pick best.
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR), "auto_upscale_clahe_clean"


def run_tesseract(img_bgr: np.ndarray, lang: str, psm: int) -> tuple[str, List[WordBox]]:
    config = f"--oem 3 --psm {psm} -c preserve_interword_spaces=1"
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    raw_text = pytesseract.image_to_string(pil_img, lang=lang, config=config)
    data = pytesseract.image_to_data(pil_img, lang=lang, config=config, output_type=pytesseract.Output.DICT)

    words: List[WordBox] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if conf < 0:
            continue
        words.append(WordBox(
            text=text,
            confidence=round(conf, 1),
            bbox=[int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])],
            line_num=int(data["line_num"][i]),
            block_num=int(data["block_num"][i]),
        ))
    return raw_text.strip(), words




def ocr_quality_score(raw_text: str, words: List[WordBox]) -> float:
    """Heuristic score to choose the best preprocessing/PSM pass."""
    if not raw_text.strip() or not words:
        return 0.0
    confs = [w.confidence for w in words if w.confidence >= 0]
    avg = float(np.mean(confs)) if confs else 0.0
    useful_words = sum(1 for w in words if re.search(r"[A-Za-z0-9]", w.text))
    text_bonus = min(len(raw_text) / 80.0, 25.0)
    return avg + min(useful_words, 80) * 0.35 + text_bonus


def run_best_tesseract(img_bgr: np.ndarray, lang: str, requested_psm: int, preprocess_mode: str):
    """
    For real documents, one preprocessing setting rarely works for every image.
    Auto mode tries multiple preprocessing methods and page segmentation modes,
    then picks the result with the best confidence/readability score.
    """
    if preprocess_mode != "auto":
        processed, prep_name = preprocess_document(img_bgr, preprocess_mode)
        raw_text, words = run_tesseract(processed, lang, requested_psm)
        return raw_text, words, processed, prep_name, requested_psm

    candidates = []
    for mode in ["clean", "original", "threshold"]:
        processed, prep_name = preprocess_document(img_bgr, mode)
        for psm in [requested_psm, 6, 11, 3]:
            try:
                raw_text, words = run_tesseract(processed, lang, psm)
                candidates.append((ocr_quality_score(raw_text, words), raw_text, words, processed, prep_name, psm))
            except Exception:
                continue

    if not candidates:
        processed, prep_name = preprocess_document(img_bgr, "clean")
        raw_text, words = run_tesseract(processed, lang, requested_psm)
        return raw_text, words, processed, prep_name, requested_psm

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, raw_text, words, processed, prep_name, psm_used = candidates[0]
    return raw_text, words, processed, f"{prep_name}_psm{psm_used}", psm_used


def group_lines(words: List[WordBox]) -> List[str]:
    grouped: Dict[tuple, List[WordBox]] = {}
    for w in words:
        key = (w.block_num, w.line_num)
        grouped.setdefault(key, []).append(w)
    lines = []
    for key in sorted(grouped.keys()):
        line_words = sorted(grouped[key], key=lambda x: x.bbox[0])
        line = " ".join(w.text for w in line_words).strip()
        if line:
            lines.append(line)
    return lines


def annotate_words(img_bgr: np.ndarray, words: List[WordBox], low_threshold: float = 60) -> str:
    annotated = img_bgr.copy()
    for w in words:
        x, y, bw, bh = w.bbox
        if w.confidence < low_threshold:
            color = (60, 60, 255)  # red-ish BGR
        else:
            color = (168, 33, 107)  # purple-ish BGR
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
        label = f"{int(w.confidence)}%"
        cv2.putText(annotated, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return encode_bgr_to_data_url(annotated)


def llm_correct_text(text: str, provider: str, model: str) -> tuple[Optional[str], Optional[str]]:
    if not text.strip():
        return None, "No text to correct"

    prompt = (
        "You are correcting OCR output from a document image.\n"
        "Fix only obvious OCR spelling, spacing, punctuation, and line-break mistakes.\n"
        "Do not add new information. Do not explain. Return only corrected text.\n\n"
        f"OCR TEXT:\n{text}"
    )

    if provider.lower() == "ollama":
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=60,
            )
            response.raise_for_status()
            return response.json().get("response", "").strip(), None
        except Exception as exc:
            return None, f"LLM correction skipped: Ollama not available or model not pulled ({exc})"

    return None, "Unsupported LLM provider. Use Ollama for this local project."


@app.exception_handler(Exception)
def global_exception_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": f"Server error: {exc}"})


@app.get("/")
def root():
    return FileResponse("static/index.html")


@app.post("/document-ocr", response_model=DocumentOCRResponse)
def document_ocr(req: DocumentOCRRequest):
    warnings: List[str] = []
    img = decode_image_to_bgr(req.image_base64)

    try:
        raw_text, words, processed, prep_name, psm_used = run_best_tesseract(
            img, req.language, req.psm, req.preprocess
        )
    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Tesseract OCR is not installed or not added to PATH. Install Tesseract, then restart the server."
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tesseract OCR failed: {exc}")

    if not raw_text and not words:
        warnings.append("No readable text detected. Try a clearer image, crop closer, or switch preprocessing mode.")

    confidences = [w.confidence for w in words if w.confidence >= 0]
    avg_conf = round(float(np.mean(confidences)), 1) if confidences else 0.0
    if avg_conf and avg_conf < 60:
        warnings.append(
            "OCR confidence is low. For best results upload the original high-resolution image/PDF, crop closer to the text, or avoid screenshots with tiny text."
        )
    low_words = [w for w in words if w.confidence < 60]
    lines = group_lines(words)

    corrected = None
    if req.use_llm:
        corrected, warning = llm_correct_text(raw_text, req.llm_provider, req.llm_model)
        if warning:
            warnings.append(warning)

    annotated = annotate_words(processed, words)

    return DocumentOCRResponse(
        raw_text=raw_text,
        corrected_text=corrected,
        average_confidence=avg_conf,
        low_confidence_words=low_words[:50],
        words=words[:300],
        lines=lines,
        word_count=len(words),
        line_count=len(lines),
        annotated_image=annotated,
        preprocessing_used=prep_name,
        llm_used=bool(corrected),
        warnings=warnings,
    )


# ---------- Numeric handwritten digit OCR mode ----------

def find_digit_boxes(img_bgr: np.ndarray) -> List[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = img_bgr.shape[:2]
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < max(40, (w_img * h_img) * 0.0002):
            continue
        if w > w_img * 0.45 or h > h_img * 0.8:
            continue
        aspect = w / max(1, float(h))
        if aspect > 2.2 or aspect < 0.08:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: (b[1] // 40, b[0]))
    return boxes[:25]


def preprocess_digit_crop(crop_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(th)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        th = th[y:y+h, x:x+w]

    h, w = th.shape
    size = max(h, w)
    square = np.zeros((size, size), dtype=np.uint8)
    yoff = (size - h) // 2
    xoff = (size - w) // 2
    square[yoff:yoff+h, xoff:xoff+w] = th

    resized = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[4:24, 4:24] = resized
    arr = canvas.astype("float32") / 255.0
    return np.expand_dims(arr, axis=(0, -1))


@app.post("/numeric-ocr", response_model=NumericOCRResponse)
def numeric_ocr(req: NumericOCRRequest):
    if mnist_model is None:
        raise HTTPException(status_code=500, detail="MNIST model not found. Place mnist_model.h5 in the project root.")

    warnings: List[str] = []
    img = decode_image_to_bgr(req.image_base64)
    img = resize_for_ocr(img, 1400)
    boxes = find_digit_boxes(img)

    if not boxes:
        raise HTTPException(status_code=422, detail="No digit regions found. Crop closer to the numeric field and try again.")

    results: List[DigitBox] = []
    for x, y, w, h in boxes:
        pad = 8
        x1, y1 = max(0, x-pad), max(0, y-pad)
        x2, y2 = min(img.shape[1], x+w+pad), min(img.shape[0], y+h+pad)
        crop = img[y1:y2, x1:x2]
        arr = preprocess_digit_crop(crop)
        probs = mnist_model.predict(arr, verbose=0)[0]
        order = np.argsort(probs)[::-1][:3]
        digit = int(order[0])
        conf = round(float(probs[digit]) * 100, 1)
        top3 = [{"digit": int(i), "confidence": round(float(probs[i]) * 100, 1)} for i in order]
        results.append(DigitBox(digit=digit, confidence=conf, bbox=[x, y, w, h], top3=top3))

    full_number = "".join(str(d.digit) for d in results)
    avg_conf = round(float(np.mean([d.confidence for d in results])), 1) if results else 0
    low = [d for d in results if d.confidence < req.low_conf_threshold]

    if len(full_number) > 18:
        in_words = "Too long for safe amount-to-words conversion"
        warnings.append("Many digit-like objects were detected. Crop closer to the numeric field for better results.")
    elif num2words and full_number:
        try:
            in_words = num2words(int(full_number)).capitalize()
        except Exception:
            in_words = full_number
    else:
        in_words = full_number

    annotated = img.copy()
    for d in results:
        x, y, w, h = d.bbox
        color = (60, 60, 255) if d.confidence < req.low_conf_threshold else (168, 33, 107)
        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
        cv2.putText(annotated, f"{d.digit} {d.confidence:.0f}%", (x, max(14, y-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return NumericOCRResponse(
        full_number=full_number,
        in_words=in_words,
        digits=results,
        digit_count=len(results),
        average_confidence=avg_conf,
        low_confidence_digits=low,
        annotated_image=encode_bgr_to_data_url(annotated),
        warnings=warnings,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "paragraph_ocr": "tesseract",
        "numeric_ocr_model_loaded": mnist_model is not None,
        "version": "3.0",
    }


app.mount("/static", StaticFiles(directory="static"), name="static")
