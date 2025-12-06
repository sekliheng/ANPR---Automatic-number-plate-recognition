import re
import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR
from rapidfuzz import process, fuzz


class ANPRProcessor:
    PLATE_REGEX = re.compile(r"[A-Z0-9\-]{3,12}")  # adjust to your format

    EN_PROVINCES = [
        "PHNOM PENH", "SIEM REAP", "KAMPONG CHAM", "KANDAL", "TAKEO", "BATTAMBANG",
        "KAMPOT", "PREY VENG", "SVAY RIENG", "KOH KONG", "STUNG TRENG", "KRATIE",
        "PURSAT", "MONDULKIRI", "RATANAKIRI", "ODDAR MEANCHEY", "BANTEAY MEANCHEY",
        "PAILIN", "KAMPONG THOM", "KAMPONG SPEU", "PREAH VIHEAR", "PREAH SIHANOUK"
    ]

    def __init__(self, model_path="models/best.pt", ocr_lang="en"):
        # 1) YOLO model
        self.model = YOLO(model_path)

        # 2) PaddleOCR
        self.ocr = PaddleOCR(
            lang=ocr_lang,
            use_textline_orientation=True
        )

    # -----------------------------
    # Helpers
    # -----------------------------
    @staticmethod
    def pad_box(x1, y1, x2, y2, w, h, pad=0.10):
        """Pad a box by a % of its size and clamp to image bounds."""
        bw, bh = x2 - x1, y2 - y1
        dx, dy = int(bw * pad), int(bh * pad)
        nx1, ny1 = max(0, x1 - dx), max(0, y1 - dy)
        nx2, ny2 = min(w - 1, x2 + dx), min(h - 1, y2 + dy)
        return nx1, ny1, nx2, ny2

    @staticmethod
    def preprocess_for_ocr(plate_bgr):
        """Denoise + local contrast + binarize, then 3-channel for PaddleOCR."""
        # Upscale small plates
        ph, pw = plate_bgr.shape[:2]
        scale = 4 if max(ph, pw) < 120 else 2
        plate_bgr = cv2.resize(plate_bgr, (pw * scale, ph * scale), interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)

        # Gentle denoise (preserve edges)
        gray = cv2.bilateralFilter(gray, d=7, sigmaColor=30, sigmaSpace=30)

        # Local contrast (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # OTSU binarization (try both polarities)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, th_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Pick the version where text likely white on black background ratio looks reasonable
        fg_ratio = cv2.countNonZero(th) / th.size
        fg_ratio_inv = cv2.countNonZero(th_inv) / th_inv.size
        best = th if 0.05 < fg_ratio < 0.95 else th_inv  # avoid all-white or all-black

        # Light morphology to connect broken strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        best = cv2.morphologyEx(best, cv2.MORPH_CLOSE, kernel, iterations=1)

        # PaddleOCR expects 3-channel
        return cv2.cvtColor(best, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def crop_english_strip(image, x1, y1, x2, y2, pad_ratio=0.15, strip_ratio=0.25):
        H, W = image.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        dx, dy = int(bw * pad_ratio), int(bh * pad_ratio)
        X1, Y1 = max(0, x1 - dx), max(0, y1 - dy)
        X2, Y2 = min(W - 1, x2 + dx), min(H - 1, y2 + dy)
        roi = image[Y1:Y2, X1:X2]
        if roi.size == 0:
            return None
        # take top 25% of the plate as the English header area
        strip_h = max(10, int(roi.shape[0] * strip_ratio))
        return roi[:strip_h, :]

    def detect_province_english(self, strip_img):
        """Optional: detect province text in English strip."""
        if strip_img is None or strip_img.size == 0:
            return None, 0.0

        preds = self.ocr.predict(strip_img)
        if not preds:
            return None, 0.0

        data = preds[0] or {}
        texts = data.get("rec_texts") or []
        scores = data.get("rec_scores") or []

        if not texts or not scores:
            return None, 0.0

        combined_text = " ".join([t.upper().strip() for t in texts])
        match, score, _ = process.extractOne(
            combined_text,
            self.EN_PROVINCES,
            scorer=fuzz.WRatio
        )
        return match, score / 100.0

    # -----------------------------
    # Main public function
    # -----------------------------
    def process_image(self, image_path, show=False, save_path=None):
        
        print(f">>>>>> Processing image: {image_path}")
        
        # 3) Load image
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image at: {image_path}")
        orig_img = img.copy()

        H, W = orig_img.shape[:2]

        # 4) YOLO plate detection
        res = self.model.predict(source=img, conf=0.45, iou=0.5, verbose=False)[0]
        boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []

        print(f"Detected {len(boxes_xyxy)} license plates.")

        results = []

        for i, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = map(int, box[:4])
            det_conf = float(confs[i]) if len(confs) > i else 0.0
            
            det_conf = round(det_conf, 4) * 100  # to %

            # Pad crop
            x1, y1, x2, y2 = self.pad_box(x1, y1, x2, y2, W, H, pad=0.12)
            plate_crop = orig_img[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            proc = self.preprocess_for_ocr(plate_crop)

            # -------------------------
            # PaddleOCR
            # -------------------------
            preds = self.ocr.predict(proc)
            plate_text = ""
            best_score = 0.0

            if preds:
                out = preds[0]
                texts = out.get("rec_texts", [])
                scores = out.get("rec_scores", [])
                
                print(f"OCR Texts: {texts}")

                if texts and scores:
                    pairs = [(t.strip().upper(), s) for t, s in zip(texts, scores) if s >= 0.50]
                    pairs = [("".join(re.findall(r"[A-Z0-9\-]", t)), s) for t, s in pairs]
                    pairs = [(t, s) for t, s in pairs if len(t) >= 3]

                    if pairs:
                        best = max(pairs, key=lambda x: x[1])
                        plate_text, best_score = best[0], best[1]

            ocr_score_pct = round(best_score, 2) * 100  # to %

            print(
                f"Plate number{i + 1}: '{plate_text}' "
                f"=> (OCR scores:{ocr_score_pct} %) => (det_conf={det_conf:.2f})"
            )

            # Draw on image
            color = (0, 220, 0) if plate_text else (0, 165, 255)
            cv2.rectangle(orig_img, (x1, y1), (x2, y2), color, 2)
            label = plate_text if plate_text else f"Plate {i + 1} ({det_conf:.2f})"

            cv2.putText(
                orig_img, label, (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA
            )

            # scores text
            text_color = (255, 255, 255)
            pos_x = x1 + 10
            pos_y = y2 + 10
            scores_label = f"OCR={ocr_score_pct}% Detect={det_conf:.2f}"
            cv2.putText(
                orig_img, scores_label, (pos_x, pos_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1, cv2.LINE_AA
            )

            result_item = {
                "index": i + 1,
                "box": [x1, y1, x2, y2],
                "plate_text": plate_text,
                "ocr_score": ocr_score_pct,
                "det_conf": det_conf,
            }
            results.append(result_item)

        # Show / Save if needed
        if save_path is not None:
            cv2.imwrite(save_path, orig_img)
            print(f"✅ ANPR Completed. Output saved as '{save_path}'")

        if show:
            cv2.imshow("ANPR Result", orig_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return results, orig_img


# ----------------------------------
# Example usage
# ----------------------------------
if __name__ == "__main__":
    anpr = ANPRProcessor(model_path="model.pt", ocr_lang="en")
    img_path = r"images\test3.jpg"

    results, annotated_img = anpr.process_image(
        image_path=img_path,
        show=True,                # set False if running on server
        save_path="anpr_output.jpg"
    )

    print("Final results:")
    for r in results:
        print(r)
