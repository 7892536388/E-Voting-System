import time
from pathlib import Path
import cv2
import numpy as np
import argparse
from omegaconf import OmegaConf
from age.src.factory import get_model

# ---------------------------
# CONFIG
# ---------------------------
weight_file = "age/pretrained_models/EfficientNetB3_224_weights.11-3.44.hdf5"
margin = 0.4
CONF_THRESH = 0.7  # same as your res10 code
PROTOTXT = "age/deploy.prototxt"
CAFFEMODEL = "age/res10_300x300_ssd_iter_140000_fp16.caffemodel"

# ---------------------------
# LOAD RES10 FACE DETECTOR
# ---------------------------
if not (Path(PROTOTXT).exists() and Path(CAFFEMODEL).exists()):
    raise FileNotFoundError(
        "Missing RES10 files. Ensure deploy.prototxt and res10_300x300_ssd_iter_140000_fp16.caffemodel are present."
    )
face_net = cv2.dnn.readNetFromCaffe(PROTOTXT, CAFFEMODEL)

# ---------------------------
# LOAD AGE MODEL (unchanged)
# ---------------------------
model_name, img_size = Path(weight_file).stem.split("_")[:2]
img_size = int(img_size)
cfg = OmegaConf.from_dotlist([f"model.model_name={model_name}", f"model.img_size={img_size}"])
model = get_model(cfg)
model.load_weights(weight_file)
print("model loaded")

# ---------------------------
# DRAW LABEL (unchanged)
# ---------------------------
def draw_label(image, point, label, font=cv2.FONT_HERSHEY_SIMPLEX,
               font_scale=0.8, thickness=1):
    size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    x, y = point
    cv2.rectangle(image, (x, y - size[1]), (x + size[0], y), (255, 0, 0), cv2.FILLED)
    cv2.putText(image, label, point, font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)

# ---------------------------
# Wrapper class to mimic dlib rect API
# ---------------------------
class RectLike:
    def __init__(self, x1, y1, x2, y2):
        self._l, self._t, self._r, self._b = int(x1), int(y1), int(x2), int(y2)
    def left(self): return self._l
    def top(self): return self._t
    def right(self): return self._r
    def bottom(self): return self._b
    def width(self): return self._r - self._l
    def height(self): return self._b - self._t

# ---------------------------
# RES10 detector with dlib-like interface
# Signature matches your usage: detector(input_img, 1)
# You pass RGB; RES10 expects BGR, so we convert back.
# ---------------------------
def res10_detector(input_img_rgb, _unused_upsample=1):
    # Convert RGB -> BGR for OpenCV DNN
    frame_bgr = cv2.cvtColor(input_img_rgb, cv2.COLOR_RGB2BGR)
    (h, w) = frame_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame_bgr, (300, 300)),
                                 1.0, (300, 300), (104.0, 177.0, 123.0),
                                 swapRB=False, crop=False)
    face_net.setInput(blob)
    detections = face_net.forward()

    rects = []
    for i in range(0, detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < CONF_THRESH:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")

        # clamp within image
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w - 1, x2); y2 = min(h - 1, y2)

        if x2 > x1 and y2 > y1:
            rects.append(RectLike(x1, y1, x2, y2))
    return rects

# ---------------------------
# AGE DETECTION LOOP (minimal changes)
# Replaces dlib detector with RES10 via res10_detector above.
# Everything else stays the same.
# ---------------------------
def detect_age(detector, margin, img_size, model, img):
        # You previously used RGB for dlib detection only; we keep that pattern.
        # input_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w, _ = np.shape(img)
        print("Running age detection")
        # detect faces using RES10 detector (returns dlib-like rects)
        try:
            detected = detector(img, 1)
        except Exception as e:
            print(e)
            return
        # detected = detector(input_img, 1)
        faces = np.empty((len(detected), img_size, img_size, 3), dtype=np.uint8)

        if len(detected) > 0:
            for i, d in enumerate(detected):
                x1, y1, x2, y2 = d.left(), d.top(), d.right() + 1, d.bottom() + 1
                w, h = d.width(), d.height()
                xw1 = max(int(x1 - margin * w), 0)
                yw1 = max(int(y1 - margin * h), 0)
                xw2 = min(int(x2 + margin * w), img_w - 1)
                yw2 = min(int(y2 + margin * h), img_h - 1)

                # draw original face box (without margin), in BGR img
                cv2.rectangle(img, (d.left(), d.top()), (d.right(), d.bottom()), (255, 0, 0), 2)

                # IMPORTANT: faces were previously taken from BGR 'img', not RGB.
                # Preserve that to match your model’s expected preprocessing.
                crop = img[yw1:yw2 + 1, xw1:xw2 + 1]
                if crop.size == 0:
                    # skip invalid crop
                    continue
                faces[i] = cv2.resize(crop, (img_size, img_size))

            # predict ages of the detected faces (unchanged)
            if len(detected) > 0:
                results = model.predict(faces)
                ages = np.arange(0, 101).reshape(101, 1)
                predicted_ages = results[1].dot(ages).flatten()

                # print/average using your logic
                # (use i from last loop – replicate your original approach)
                if len(predicted_ages) > 0:
                    actual_age = int(predicted_ages[min(len(predicted_ages)-1, i)])
                    print("Age is: ", int(predicted_ages[min(len(predicted_ages)-1, i)]))
                    return actual_age


def main(frame):
    # Swap in the RES10 detector
    age = detect_age(res10_detector, margin, img_size, model,frame)
    return age

count = 0
# main()
