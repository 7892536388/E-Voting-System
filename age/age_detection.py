import time

from pathlib import Path
import cv2
import dlib
import numpy as np
import argparse
from contextlib import contextmanager
from omegaconf import OmegaConf
from age.src.factory import get_model

weight_file = "age/pretrained_models/EfficientNetB3_224_weights.11-3.44.hdf5"
margin = 0.4

detector = dlib.get_frontal_face_detector()

model_name, img_size = Path(weight_file).stem.split("_")[:2]

img_size = int(img_size)
cfg = OmegaConf.from_dotlist([f"model.model_name={model_name}", f"model.img_size={img_size}"])
model = get_model(cfg)
model.load_weights(weight_file)
print("model loaded")


def draw_label(image, point, label, font=cv2.FONT_HERSHEY_SIMPLEX,
               font_scale=0.8, thickness=1):
    size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    x, y = point
    cv2.rectangle(image, (x, y - size[1]), (x + size[0], y), (255, 0, 0), cv2.FILLED)
    cv2.putText(image, label, point, font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)


def detect_age(detector,margin,img_size,model):
    global cap
    global count
    age_avg = 0
    count = 0
    cap = cv2.VideoCapture(0)
    while True:
        ret, img = cap.read()
        if not ret:
            break
        input_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w, _ = np.shape(input_img)

        # detect faces using dlib detector
        
        detected = detector(input_img, 1)
        faces = np.empty((len(detected), img_size, img_size, 3))

        if len(detected) > 0:
            for i, d in enumerate(detected):
                x1, y1, x2, y2, w, h = d.left(), d.top(), d.right() + 1, d.bottom() + 1, d.width(), d.height()
                xw1 = max(int(x1 - margin * w), 0)
                yw1 = max(int(y1 - margin * h), 0)
                xw2 = min(int(x2 + margin * w), img_w - 1)
                yw2 = min(int(y2 + margin * h), img_h - 1)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                # cv2.rectangle(img, (xw1, yw1), (xw2, yw2), (255, 0, 0), 2)
                faces[i] = cv2.resize(img[yw1:yw2 + 1, xw1:xw2 + 1], (img_size, img_size))

            # predict ages and genders of the detected faces
            results = model.predict(faces)
            # predicted_genders = results[0]
            ages = np.arange(0, 101).reshape(101, 1)
            predicted_ages = results[1].dot(ages).flatten()
            print("Age is: ", int(predicted_ages[i]))
            age_avg = age_avg + int(predicted_ages[i])
            count = count+1
            if(count == 10):
                age_avg = age_avg/10
                print("Final Age is: ", age_avg)
                count=0                   
                cap.release()
                cv2.destroyAllWindows()
                break
                # main()
                # sys.exit()
            # draw results
            for i, d in enumerate(detected):
                label = "{}".format(int(predicted_ages[i]))
                draw_label(img, (d.left(), d.top()), label)

        cv2.imshow("Age Detection", img)
        key = cv2.waitKey(1)

        if key == 27:  # ESC
            break

    return age_avg
def main():
    age = detect_age(detector,margin,img_size,model)
    return age



count=0
# main()
