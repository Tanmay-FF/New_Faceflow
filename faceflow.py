import os
import cv2
import numpy as np
import onnxruntime as ort
from time import perf_counter as time
from skimage import transform as trans
import argparse

from onnxruntime_extensions import get_library_path

# ------------------------------------------------------------------------------
# 1. AGGRESSIVE CPU THREAD CONTROL
# ------------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
cv2.setNumThreads(1)

# ------------------------------------------------------------------------------
# 2. ALIGNMENT TEMPLATE
# ------------------------------------------------------------------------------
IMG_SIZE = 112
SCALE_RATIO = 0.65
SHIFT_Y = 0.16
PADDING_RATIO_H = 0.3
PADDING_RATIO_W = 0.23
MASK_CLASSES = ["Mask", "Non-Mask"]
FACE_CLASSES = ["Face-Only", "Non-Face"]

TEMPLATE = np.float32([
    (0.07923969, 0.33922374), (0.08292195, 0.45695537), (0.09679271, 0.57564802),
    (0.12214152, 0.69192160), (0.16868786, 0.80034126), (0.23978939, 0.89573250),
    (0.32566245, 0.97706876), (0.42231828, 1.04329000), (0.53177780, 1.06080371),
    (0.64129630, 1.03981924), (0.73810587, 0.97226883), (0.82444436, 0.88962408),
    (0.89479268, 0.79249416), (0.93939549, 0.68154664), (0.96111934, 0.56223825),
    (0.97057984, 0.44175893), (0.97119327, 0.32211874), (0.16384622, 0.24915174),
    (0.21780355, 0.20425586), (0.29129935, 0.19236732), (0.36746024, 0.20358221),
    (0.43929451, 0.23313560), (0.58644596, 0.22814164), (0.66015267, 0.19592384),
    (0.73746645, 0.18236098), (0.81323655, 0.19282801), (0.87075719, 0.23529338),
    (0.51534534, 0.31863546), (0.51622145, 0.39620045), (0.51711886, 0.47379769),
    (0.51816430, 0.55315780), (0.43370116, 0.60405446), (0.47550124, 0.62076344),
    (0.52071293, 0.63426822), (0.56587411, 0.61879658), (0.60705400, 0.60157672),
    (0.25241872, 0.33105226), (0.29866302, 0.30264635), (0.35574972, 0.30302065),
    (0.40371898, 0.33867711), (0.35250718, 0.34998762), (0.29679176, 0.35047898),
    (0.63132608, 0.33413667), (0.67907338, 0.29645404), (0.73597236, 0.29472129),
    (0.78286538, 0.32130528), (0.74031227, 0.34184938), (0.68499850, 0.34373433),
    (0.35316776, 0.74618916), (0.41458778, 0.71905384), (0.47767765, 0.70683589),
    (0.52273290, 0.71709228), (0.56983206, 0.70541448), (0.63519581, 0.71565573),
    (0.69951672, 0.73941919), (0.63944716, 0.80523688), (0.57641051, 0.83543667),
    (0.52539841, 0.84170638), (0.47641546, 0.83750591), (0.41379549, 0.81004560),
    (0.38008479, 0.74997960), (0.47795510, 0.74513235), (0.52338979, 0.74892430),
    (0.57105779, 0.74332895), (0.67240914, 0.74417703), (0.57253962, 0.77660929),
    (0.52401065, 0.78337078), (0.47756123, 0.77847635)
])


TPL_MIN, TPL_MAX = np.min(TEMPLATE, axis=0), np.max(TEMPLATE, axis=0)
MINMAX_TEMPLATE = (TEMPLATE - TPL_MIN) / (TPL_MAX - TPL_MIN)
INNER_EYES_AND_BOTTOM_LIP = [39, 42, 57]

base_pts = MINMAX_TEMPLATE[INNER_EYES_AND_BOTTOM_LIP].copy()
base_pts = (base_pts - 0.5) * SCALE_RATIO + 0.5
base_pts[:, 1] += SHIFT_Y
DST_PTS = base_pts * IMG_SIZE

# Production-cropping destination points: pure MINMAX_TEMPLATE * 112.
PROD_DST_PTS = (IMG_SIZE * MINMAX_TEMPLATE[INNER_EYES_AND_BOTTOM_LIP]).astype(np.float32)

def estimate_norm(lmk):

    if lmk.shape != (3, 2):
        raise ValueError(f"Expected (3,2) landmarks, got {lmk.shape}")

    tform = trans.SimilarityTransform()
    tform.estimate(lmk, DST_PTS)
    return tform.params[0:2, :]

# ------------------------------------------------------------------------------
# 3. SEQUENTIAL PIPELINE CLASS
# ------------------------------------------------------------------------------
class SequentialFacePipeline:
    def __init__(self,
                 buffer_det_path,
                 det_path,
                 lm_path,
                 cls_path,
                 clear_rec_path,
                 mask_rec_path,
                 iou_thresh=0.5,
                 score_thresh=0.3,
                 save_intermediate=True,
                 html_report=False):
        self.iou_thresh = np.array([iou_thresh], dtype=np.float32)
        self.score_thresh = np.array([score_thresh], dtype=np.float32)
        self.save_intermediate = save_intermediate
        self.html_report = html_report

        providers = ['CPUExecutionProvider']

        print("[INFO] Loading models into CPU memory...")
        self.session_det_buffer = ort.InferenceSession(buffer_det_path, sess_options=self._make_session_options(), providers=providers)
        self.session_det = ort.InferenceSession(det_path, sess_options=self._make_session_options(), providers=providers)
        self.session_lm  = ort.InferenceSession(lm_path, sess_options=self._make_session_options(), providers=providers)
        self.session_rec_clear = ort.InferenceSession(clear_rec_path, sess_options=self._make_session_options(), providers=providers)
        self.session_rec_mask = ort.InferenceSession(mask_rec_path, sess_options=self._make_session_options(), providers=providers)
        self.session_cls = ort.InferenceSession(cls_path, sess_options=self._make_session_options(), providers=providers)

        self.buffer_det_input = self.session_det_buffer.get_inputs()[0].name
        self.det_input = self.session_det.get_inputs()[0].name
        self.lm_input = self.session_lm.get_inputs()[0].name
        self.rec_clear_input = self.session_rec_clear.get_inputs()[0].name
        self.rec_mask_input = self.session_rec_mask.get_inputs()[0].name
        self.rec_clear_output = self.session_rec_clear.get_outputs()[0].name
        self.rec_mask_output = self.session_rec_mask.get_outputs()[0].name

    def _make_session_options(self):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = 6
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.enable_cpu_mem_arena = True
        so.enable_mem_pattern = True

        try:
            so.register_custom_ops_library(get_library_path())
        except Exception:
            pass
        return so

    def buffer_detection(self, img, filename_base, output_directory):
        # Returns: dict[face_name] -> (padded_crop, raw_bbox_full_img), buffer_det_time
        # raw_bbox_full_img is the unpadded (x1, y1, x2, y2) in original image coords,
        # to be passed to production_cropping().
        detected_faces = {}
        input_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        input_array = np.expand_dims(input_image, axis=0)
        input_array = input_array.astype(np.uint8)

        buffer_det_start_time = time()
        outputs = self.session_det_buffer.run(None, {self.buffer_det_input: input_array})
        buffer_det_time = time() - buffer_det_start_time

        # Process Outputs
        output_names = [x.name for x in self.session_det_buffer.get_outputs()]
        output_dict = dict(zip(output_names, outputs))

        boxes = output_dict.get("detection_boxes:0")   # Shape: [1, Num, 4]
        classes = output_dict.get("detection_classes:0") # Shape: [1, Num]
        scores = output_dict.get("detection_scores:0")   # Shape: [1, Num]

        if scores is not None:
            num_detections = scores.shape[1]

            # We draw on the resized image for simplicity
            h, w, _ = img.shape

            for i in range(num_detections):
                score = scores[0][i]
                if score > self.score_thresh:
                    box = boxes[0][i]  # [ymin, xmin, ymax, xmax]
                    ymin, xmin, ymax, xmax = box

                    # Convert normalized → pixel
                    left = int(round(xmin * w))
                    right = int(round(xmax * w))
                    top = int(round(ymin * h))
                    bottom = int(round(ymax * h))

                    # --- Unpadded bbox (clipped) for production_cropping on full img ---
                    raw_left   = max(0, left)
                    raw_top    = max(0, top)
                    raw_right  = min(w, right)
                    raw_bottom = min(h, bottom)
                    if raw_right <= raw_left or raw_bottom <= raw_top:
                        continue
                    raw_bbox = np.array([raw_left, raw_top, raw_right, raw_bottom], dtype=int)

                    # Box size
                    box_w = right - left
                    box_h = bottom - top

                    # Padding
                    pad_w = box_w * PADDING_RATIO_W
                    pad_h = box_h * PADDING_RATIO_H

                    # Apply padding
                    p_left   = left   - int(round(pad_w))
                    p_right  = right  + int(round(pad_w))
                    p_top    = top    - int(round(pad_h))
                    p_bottom = bottom + int(round(pad_h))

                    # Clip once
                    p_left   = max(0, p_left)
                    p_top    = max(0, p_top)
                    p_right  = min(w, p_right)
                    p_bottom = min(h, p_bottom)

                    # Validate
                    if p_right <= p_left or p_bottom <= p_top:
                        continue

                    crop = img[p_top:p_bottom, p_left:p_right]

                    if min(crop.shape[:2]) <= 10:
                        continue
                    filename_face_det = filename_base + "_face_" + str(i)
                    detected_faces[filename_face_det] = (crop, raw_bbox)

                    if self.save_intermediate:
                        save_path = os.path.join(output_directory, "buffer_detection_output")
                        os.makedirs(save_path, exist_ok=True)
                        cv2.imwrite(os.path.join(save_path, f"{filename_face_det}_sc{score:.3f}.jpg"), crop)

        return detected_faces, buffer_det_time

    def production_cropping(self, img, bbox, filename_base, output_dir):
        """
        Mirror of detectAlignCropRecog_pipeline/production_alignAndCrop.py::production_cropping.
        Runs the 98-pt landmark model on the bbox crop and warps the FULL image to a 112x112
        thumbnail aligned via INNER_EYES_AND_BOTTOM_LIP -> MINMAX_TEMPLATE.
        Returns: thumbnail (112x112) or None, lm_time
        """
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox[:4].astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None, 0.0

        ch, cw = y2 - y1, x2 - x1
        scaler = np.array([ch, cw])

        face_crop = img[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None, 0.0

        crop_resized = cv2.resize(face_crop, (64, 64))
        crop_resized = np.expand_dims(crop_resized, axis=0).astype(np.uint8)
        crop_resized = np.ascontiguousarray(crop_resized)

        t_lm_start = time()
        ort_outputs = self.session_lm.run(None, {self.lm_input: crop_resized})
        lm_time = time() - t_lm_start

        keypoints = np.array(ort_outputs).reshape(98, 2)
        landmarks = (keypoints * scaler) + (y1, x1)  # in full-image coords (y, x)

        landmarks_xy = []
        for idx, (yy, xx) in enumerate(landmarks, start=1):
            if idx in (65, 69, 86):
                landmarks_xy.append([xx, yy])

        npLandmarks = np.float32(landmarks_xy)
        H = cv2.getAffineTransform(npLandmarks, PROD_DST_PTS)
        thumbnail = cv2.warpAffine(img, H, (IMG_SIZE, IMG_SIZE))

        if self.save_intermediate:
            d = os.path.join(output_dir, "production_cropped_for_classifier")
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"{filename_base}_PC.jpg"), thumbnail)

        return thumbnail, lm_time

    def face_detection(self, face_img, face_basename, output_dir):
        # --- STAGE 1: DETECTION ---
        blob = cv2.dnn.blobFromImage(face_img, scalefactor=1/128.0, size=(480, 360),
                                     mean=(127.0, 127.0, 127.0), swapRB=True)

        t_det_start = time()
        boxes, f_score, _ = self.session_det.run(None, {
            self.det_input: blob,
            'iou_threshold': self.iou_thresh,
            'score_threshold': self.score_thresh
        })
        det_time = time() - t_det_start

        # If no faces found, return early
        if boxes is None or len(boxes) == 0:
            return None, None, det_time

        h, w = face_img.shape[:2]

        for i, box in enumerate(boxes):
            # Crop bounding box
            x1, y1, x2, y2 = box[:4]
            if x1 <= 1: x1 *= w
            if y1 <= 1: y1 *= h
            if x2 <= 1: x2 *= w
            if y2 <= 1: y2 *= h

            bbox = np.array([x1, y1, x2, y2], dtype=int)
            x1, y1, x2, y2 = max(0, bbox[0]), max(0, bbox[1]), min(w, bbox[2]), min(h, bbox[3])
            face_crop = face_img[y1:y2, x1:x2]

            if face_crop.size == 0:
                return None, None, det_time
            if self.save_intermediate:
                save_path = os.path.join(output_dir, "RFB_face_detection_output")
                os.makedirs(save_path, exist_ok=True)
                cv2.imwrite(os.path.join(save_path, f"{face_basename}_sc{f_score[i]:.3f}.jpg"), face_crop)

        return bbox, face_crop, det_time

    def face_alignment_for_recognition(self, bbox, face_img, face_crop, filename_base, output_dir):
        """
        Recognition-only alignment: same logic as new_pipeline_MobileNet.py
        (98-pt landmarks on the RFB tight crop, modified similarity transform with
        SCALE_RATIO / SHIFT_Y, warps the padded buffer crop to 112x112).
        """
        resized = cv2.resize(face_crop, (64, 64))
        resized = np.expand_dims(resized, axis=0).astype(np.uint8)
        resized = np.ascontiguousarray(resized)

        t_lm_start = time()
        output = self.session_lm.run(None, {self.lm_input: resized})
        lm_time = (time() - t_lm_start)

        y1_box, x1_box = bbox[1], bbox[0]
        scaler = np.array([bbox[3] - bbox[1], bbox[2] - bbox[0]])
        keypoints = np.array(output).reshape(98, 2)
        landmarks = (keypoints * scaler) + (y1_box, x1_box)

        selected = [[xx, yy] for idx, (yy, xx) in enumerate(landmarks, start=1) if idx in [65, 69, 86]]
        npLandmarks = np.float32(selected)

        # Recognition-bound alignment (modified similarity transform with scale/shift).
        M = estimate_norm(npLandmarks)
        aligned = cv2.warpAffine(face_img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT)

        if self.save_intermediate:
            save_path = os.path.join(output_dir, "crop_and_aligned_output")
            os.makedirs(save_path, exist_ok=True)
            cv2.imwrite(os.path.join(save_path, f"{filename_base}_AC.jpg"), aligned)
        return aligned, lm_time

    def face_classification(self, aligned_face_img):
        face_threshold=0.49
        mask_threshold=0.33
        # Resize to 112x112
        resized = cv2.resize(aligned_face_img, (112, 112))

        # blobFromImage: normalize + HWC→NCHW
        # scalefactor=1/127.5, mean=(127.5,127.5,127.5) => (pixel - 127.5) / 127.5
        # Matches Albumentations Normalize(mean=0.5, std=0.5) used in reference training script.
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1 / 127.5,
            size=(112, 112),       # already resized, but kept for safety
            mean=(127.5, 127.5, 127.5),
            swapRB=False            # BGR throughout (model trained on BGR)
        )
        # blob shape: (1, 3, 112, 112), dtype float32 — ready as ONNX input
        classifier_start = time()
        mask_logits, face_logits = self.session_cls.run(None, {"input": blob})
        time_to_classify = time() - classifier_start

        # Softmax in numpy
        def softmax(x):
            e = np.exp(x - np.max(x))
            return e / e.sum()

        mask_probs = softmax(mask_logits[0])
        face_probs = softmax(face_logits[0])

        return {
            "face_prediction": "Face-Only" if face_probs[0] >= face_threshold else "Non-Face",
            "mask_prediction": "Mask" if mask_probs[0] >= mask_threshold else "Non-Mask",
            "face_probs": dict(zip(FACE_CLASSES, face_probs)),
            "mask_probs": dict(zip(MASK_CLASSES, mask_probs))
        }, time_to_classify

    def face_embedding_generation(self, aligned_face_img, classify_result):

        if classify_result['face_prediction'] == "Non-Face":
            return None, None

        elif classify_result['mask_prediction'] == "Mask":
            img_blob = cv2.dnn.blobFromImage(aligned_face_img, scalefactor=0.007843137,
                                             size=(112, 112), mean=(127.5, 127.5, 127.5), swapRB=True)

            t_rec_start = time()
            emb = self.session_rec_mask.run([self.rec_mask_output], {self.rec_mask_input: img_blob})[0]
            rec_time = (time() - t_rec_start)

            return cv2.normalize(emb, emb), rec_time

        else:
            img_blob = cv2.dnn.blobFromImage(aligned_face_img, scalefactor=0.007843137,
                                             size=(112, 112), mean=(127.5, 127.5, 127.5), swapRB=True)

            t_rec_start = time()
            emb = self.session_rec_clear.run([self.rec_clear_output], {self.rec_clear_input: img_blob})[0]
            rec_time = (time() - t_rec_start)

            return cv2.normalize(emb, emb), rec_time

    def process_single_image(self, img_path, output_dir):
        """Processes a single image end-to-end and saves aligned crops.

        Returns a dict carrying per-image timings, per-model invocation counts
        (needed for correct per-call averages), detection/classification
        counters, and a list of per-face detail dicts (classifier output, etc.).
        """
        filename_base = os.path.splitext(os.path.basename(img_path))[0]
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️  Could not read image: {img_path}")
            return {"read_ok": False, "img_path": img_path}

        t_pipeline_start = time()

        # Timing accumulators (seconds, pure inference per model)
        buffer_time    = 0.0
        det_time_total = 0.0
        lm_time_total  = 0.0
        cls_time_total = 0.0
        rec_time_total = 0.0
        faces_processed = 0

        # Per-model invocation counters — used to compute TRUE per-call averages.
        buffer_inv = 0
        det_inv    = 0
        lm_inv     = 0
        cls_inv    = 0
        rec_inv    = 0

        # Detection & classification counters
        buffer_face_count = 0
        rfb_confirmed     = 0
        non_face_count    = 0
        mask_face_count   = 0
        clear_face_count  = 0

        # Per-face detail dicts (classifier output, outcome, thumb/src paths).
        face_details = []

        # Thumbs only when HTML report is enabled.
        thumb_dir = os.path.join(output_dir, "_report_thumbs") if self.html_report else None
        if thumb_dir:
            os.makedirs(thumb_dir, exist_ok=True)

        # --- STAGE 1: BUFFER DETECTION ---
        buffer_out, buffer_time = self.buffer_detection(img, filename_base, output_dir)
        buffer_inv = 1  # buffer detector always runs exactly once per readable image
        buffer_face_count = len(buffer_out)

        if buffer_face_count == 0:
            total_pipeline_time = time() - t_pipeline_start
            overhead_time = total_pipeline_time - buffer_time
            return {
                "read_ok": True, "img_path": img_path,
                "faces_processed": 0,
                "buffer_time": buffer_time, "det_time": 0.0, "lm_time": 0.0,
                "cls_time": 0.0, "rec_time": 0.0,
                "overhead_time": overhead_time, "total_time": total_pipeline_time,
                "buffer_inv": buffer_inv, "det_inv": 0, "lm_inv": 0,
                "cls_inv": 0, "rec_inv": 0,
                "buffer_face_count": 0, "rfb_confirmed": 0,
                "non_face_count": 0, "mask_face_count": 0, "clear_face_count": 0,
                "face_details": [],
            }

        for face_name, (detected_face, raw_bbox) in buffer_out.items():

            # --- STAGE 2: PRODUCTION CROPPING FOR CLASSIFIER ---
            # Uses the unpadded buffer bbox on the FULL image. Internally runs the
            # 98-pt landmark model on the bbox crop and warps the full image to 112x112.
            aligned_classifier, prod_lm_time = self.production_cropping(
                img, raw_bbox, face_name, output_dir
            )

            if aligned_classifier is None:
                # Returned before the landmark model ran (degenerate bbox).
                face_details.append({
                    "face_name": face_name, "source_image": img_path,
                    "outcome": "Dropped-ProdCrop", "thumb_path": None,
                    "face_prediction": "", "mask_prediction": "",
                    "face_only_prob": "", "non_face_prob": "",
                    "mask_prob": "", "non_mask_prob": "",
                    "rfb_ran": False, "rfb_confirmed": False,
                    "embedding_generated": False,
                })
                continue

            # Landmark model ran once inside production_cropping.
            lm_time_total += prod_lm_time
            lm_inv += 1

            # --- STAGE 3: CLASSIFICATION ---
            classify_out, classify_time = self.face_classification(aligned_classifier)
            cls_time_total += classify_time
            cls_inv += 1

            # Thumb for HTML report — prefer recognition-aligned image; fall back
            # to production_cropped if recognition branch never runs.
            thumb_path = None

            # --- STAGE 4: RFB DETECTION (only for recognition path) ---
            # Skip entirely if classifier already rejected the face.
            aligned_recognition = None
            rfb_ran = False
            box_found = False
            if classify_out['face_prediction'] != "Non-Face":
                bbox, face_crop, det_time = self.face_detection(detected_face, face_name, output_dir)
                det_time_total += det_time
                det_inv += 1  # RFB ran for every classifier-accepted face
                rfb_ran = True
                if bbox is not None:
                    rfb_confirmed += 1
                    box_found = True
                    # --- STAGE 5: ALIGN FOR RECOGNITION ---
                    aligned_recognition, ldmk_time = self.face_alignment_for_recognition(
                        bbox, detected_face, face_crop, face_name, output_dir
                    )
                    lm_time_total += ldmk_time
                    lm_inv += 1  # landmark model ran a second time for recognition alignment

            # Save thumb for HTML report.
            if thumb_dir:
                thumb_img = aligned_recognition if aligned_recognition is not None else aligned_classifier
                thumb_path = os.path.join(thumb_dir, f"{face_name}.jpg")
                cv2.imwrite(thumb_path, thumb_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

            # --- STAGE 6: EMBEDDING GENERATION ---
            img_embedding = None
            rec_time = None
            if aligned_recognition is not None:
                img_embedding, rec_time = self.face_embedding_generation(aligned_recognition, classify_out)
                if rec_time is not None:
                    rec_inv += 1

            faces_processed += 1
            rec_time_total += (rec_time if rec_time is not None else 0.0)

            # Track classification outcome
            if classify_out['face_prediction'] == "Non-Face":
                non_face_count += 1
                outcome = "Non-Face"
            elif classify_out['mask_prediction'] == "Mask":
                mask_face_count += 1
                outcome = "MaskNet" if aligned_recognition is not None else "MaskNet-NoRFB"
            else:
                clear_face_count += 1
                outcome = "ClearFR" if aligned_recognition is not None else "ClearFR-NoRFB"

            face_details.append({
                "face_name": face_name, "source_image": img_path,
                "outcome": outcome, "thumb_path": thumb_path,
                "face_prediction": classify_out['face_prediction'],
                "mask_prediction": classify_out['mask_prediction'],
                "face_only_prob": float(classify_out['face_probs']['Face-Only']),
                "non_face_prob": float(classify_out['face_probs']['Non-Face']),
                "mask_prob": float(classify_out['mask_probs']['Mask']),
                "non_mask_prob": float(classify_out['mask_probs']['Non-Mask']),
                "rfb_ran": rfb_ran, "rfb_confirmed": box_found,
                "embedding_generated": img_embedding is not None,
            })

            if img_embedding is not None:
                save_path = os.path.join(output_dir, "embedding_output")
                os.makedirs(save_path, exist_ok=True)
                np.savetxt(os.path.join(save_path, f"{face_name}_emb.txt"), np.asanyarray(img_embedding))

        total_pipeline_time = time() - t_pipeline_start
        overhead_time = total_pipeline_time - (
                        buffer_time +
                        det_time_total +
                        lm_time_total +
                        cls_time_total +
                        rec_time_total
                        )

        return {
            "read_ok": True, "img_path": img_path,
            "faces_processed": faces_processed,
            "buffer_time": buffer_time, "det_time": det_time_total,
            "lm_time": lm_time_total, "cls_time": cls_time_total,
            "rec_time": rec_time_total,
            "overhead_time": overhead_time, "total_time": total_pipeline_time,
            "buffer_inv": buffer_inv, "det_inv": det_inv, "lm_inv": lm_inv,
            "cls_inv": cls_inv, "rec_inv": rec_inv,
            "buffer_face_count": buffer_face_count, "rfb_confirmed": rfb_confirmed,
            "non_face_count": non_face_count, "mask_face_count": mask_face_count,
            "clear_face_count": clear_face_count,
            "face_details": face_details,
        }


# ------------------------------------------------------------------------------
# 4. HTML REPORT
# ------------------------------------------------------------------------------
def write_html_report(output_folder, face_outcomes,
                      total_rfb, n_nonface, n_mask, n_clear):
    """
    Emit <output_folder>/report.html grouping every detected face under its
    classification outcome (Non-Face / MaskNet / ClearFR), with thumbnails.
    """
    import html as _html

    report_path = os.path.join(output_folder, "report.html")
    base_dir = os.path.abspath(output_folder)

    def relpath(p):
        try:
            return os.path.relpath(os.path.abspath(p), base_dir).replace("\\", "/")
        except ValueError:
            return os.path.abspath(p).replace("\\", "/")

    groups = {"ClearFR": [], "MaskNet": [], "Non-Face": [], "Other": []}
    for fd in face_outcomes:
        outcome = fd["outcome"]
        key = outcome if outcome in groups else "Other"
        groups[key].append((fd["face_name"], fd["thumb_path"], fd["source_image"], outcome))

    color = {"ClearFR": "#2e7d32", "MaskNet": "#f57c00", "Non-Face": "#c62828", "Other": "#555555"}

    def card(face_name, thumb_path, src_path, outcome):
        thumb_html = (
            f'<img src="{_html.escape(relpath(thumb_path))}" loading="lazy" />'
            if thumb_path else '<div class="nothumb">no thumb</div>'
        )
        return (
            '<div class="card">'
            f'{thumb_html}'
            f'<div class="name" title="{_html.escape(face_name)}">{_html.escape(face_name)}</div>'
            f'<div class="src" title="{_html.escape(src_path)}">'
            f'<a href="{_html.escape(relpath(src_path))}" target="_blank">source</a>'
            '</div>'
            f'<div class="tag">{_html.escape(outcome)}</div>'
            '</div>'
        )

    section_blocks = []
    for outcome_key in ("ClearFR", "MaskNet", "Non-Face", "Other"):
        items = groups.get(outcome_key, [])
        cards = "\n".join(card(n, t, s, o) for n, t, s, o in items)
        section_blocks.append(
            f'<section><h2 style="color:{color[outcome_key]}">'
            f'{outcome_key} <span class="count">({len(items)})</span></h2>'
            f'<div class="grid">{cards}</div></section>'
        )

    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Pipeline report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; color: #222; }}
  h1 {{ margin: 0 0 8px 0; }}
  .summary {{ margin: 12px 0 24px 0; color: #555; }}
  .summary b {{ color: #111; }}
  h2 {{ border-bottom: 2px solid #eee; padding-bottom: 6px; }}
  .count {{ color: #888; font-weight: normal; font-size: 0.8em; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 12px; }}
  .card {{ background: #fafafa; border: 1px solid #e0e0e0; border-radius: 6px; padding: 8px; text-align: center; }}
  .card img {{ width: 112px; height: 112px; object-fit: cover; border-radius: 4px; }}
  .nothumb {{ width: 112px; height: 112px; background: #eee; color: #999; line-height: 112px; border-radius: 4px; font-size: 11px; }}
  .name {{ font-size: 11px; color: #333; margin-top: 6px; word-break: break-all; }}
  .src {{ font-size: 10px; margin-top: 2px; }}
  .src a {{ color: #1565c0; text-decoration: none; }}
  .tag {{ font-size: 10px; color: #777; margin-top: 4px; }}
</style></head>
<body>
  <h1>Pipeline report (Buffer + ProductionCrop classifier)</h1>
  <div class="summary">
    RFB confirmed: <b>{total_rfb}</b> &nbsp;|&nbsp;
    ClearFR: <b style="color:{color['ClearFR']}">{n_clear}</b> &nbsp;|&nbsp;
    MaskNet: <b style="color:{color['MaskNet']}">{n_mask}</b> &nbsp;|&nbsp;
    Non-Face: <b style="color:{color['Non-Face']}">{n_nonface}</b>
  </div>
  {''.join(section_blocks)}
</body></html>
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"\n[INFO] HTML report saved -> {report_path}")


# ------------------------------------------------------------------------------
# 5. DIRECTORY RUNNER
# ------------------------------------------------------------------------------
def process_directory(args):
    # Ensure base output directory exists
    os.makedirs(args.output_folder, exist_ok=True)

    pipeline = SequentialFacePipeline(buffer_det_path= args.buffer_detector,
                                      det_path= args.face_detector,
                                      lm_path= args.landmark,
                                      cls_path= args.classifier,
                                      clear_rec_path= args.clearface_recognition,
                                      mask_rec_path= args.maskface_recognition,
                                      save_intermediate= args.save_intermediate,
                                      html_report= args.html_report,
                                      )

    # Warmup
    dummy_img_path = "dummy_temp.jpg"
    cv2.imwrite(dummy_img_path, np.zeros((1080, 1920, 3), dtype=np.uint8))
    print("\n[INFO] Warming up pipeline...")
    for _ in range(5):
        pipeline.process_single_image(dummy_img_path, args.output_folder)
    if os.path.exists(dummy_img_path): os.remove(dummy_img_path)

    # --- RECURSIVE FILE GATHERING ---
    image_files = []
    for root, dirs, files in os.walk(args.image_folder):
        for f in files:
            if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                full_path = os.path.join(root, f)
                image_files.append(full_path)

    # --- AGGREGATORS ---
    total_images_processed = 0
    total_faces_found      = 0
    sum_pipeline_time      = 0.0
    sum_buffer_time        = 0.0
    sum_det_time           = 0.0
    sum_lm_time            = 0.0
    sum_cls_time           = 0.0
    sum_overhead_time      = 0.0
    sum_rec_time           = 0.0
    # Per-model invocation counts (denominators for TRUE per-call averages)
    total_buffer_inv       = 0
    total_det_inv          = 0
    total_lm_inv           = 0
    total_cls_inv          = 0
    total_rec_inv          = 0
    # Detection funnel
    total_buffer_faces     = 0
    total_rfb_confirmed    = 0
    # Classification breakdown
    total_non_face         = 0
    total_mask_face        = 0
    total_clear_face       = 0
    # Per-face outcome association
    all_face_outcomes      = []

    # --- CSV SETUP ---
    # per_image_metrics.csv mirrors the per-image terminal table (one row/image).
    # per_face_results.csv holds the classifier output + outcome (one row/face).
    # summary_metrics.csv holds the final aggregate report.
    per_image_csv_path = os.path.join(args.output_folder, "per_image_metrics.csv")
    per_face_csv_path  = os.path.join(args.output_folder, "per_face_results.csv")
    summary_csv_path   = os.path.join(args.output_folder, "summary_metrics.csv")

    per_image_fields = [
        "image", "rel_path", "buffer_faces", "rfb_confirmed",
        "non_face", "mask_face", "clear_face",
        "buffer_time_ms", "rfb_det_time_ms", "landmark_time_ms",
        "classifier_time_ms", "recognition_time_ms", "overhead_ms", "total_ms",
        "buffer_inv", "rfb_det_inv", "landmark_inv", "classifier_inv", "recognition_inv",
    ]
    per_face_fields = [
        "face_name", "source_image", "outcome",
        "face_prediction", "mask_prediction",
        "face_only_prob", "non_face_prob", "mask_prob", "non_mask_prob",
        "rfb_ran", "rfb_confirmed", "embedding_generated",
    ]

    import csv
    per_image_file = open(per_image_csv_path, "w", newline="", encoding="utf-8")
    per_face_file  = open(per_face_csv_path,  "w", newline="", encoding="utf-8")
    per_image_writer = csv.DictWriter(per_image_file, fieldnames=per_image_fields)
    per_face_writer  = csv.DictWriter(per_face_file,  fieldnames=per_face_fields)
    per_image_writer.writeheader()
    per_face_writer.writeheader()

    num_dashes = 124
    print(f"[INFO] Found {len(image_files)} images in recursive search.")
    print(f"[INFO] Crops saving to: {args.output_folder}")
    print("-" * num_dashes)

    print("\n[INFO] Legend:")
    print("  Buf  = Buffer detector (MobileNet) – initial face candidates")
    print("  PC   = Production cropping for classifier (98-pt LM on buffer bbox -> warpAffine on full image)")
    print("  RFB  = Refined Face Box detector – runs ONLY for recognition path, after classifier accepts the face")
    print("  NF   = Non-Face (rejected by classifier)")
    print("  Mask = Masked face (uses mask recognition model)")
    print("  Clr  = Clear face (no mask, uses standard recognition model)")
    print("")
    print("  BufT = Buffer detection time (per image)")
    print("  DetT = RFB detection time (summed per face that reached recognition)")
    print("  LM   = Landmark detection time (summed: production_cropping + recognition alignment)")
    print("  Cls  = Classification time (per face)")
    print("  Rec  = Recognition / embedding time (per face)")
    print("  Over = Overhead, time not spent in models (e.g. cropping etc)")
    print("  Total= Total pipeline time (per image, includes overhead)")
    print("-" * num_dashes)

    print(f"{'File':<20} | {'Buf':>3}->{'RFB':>3}| {'NF':>3} {'Mask':>4} {'Clr':>4} | "
          f"{'BufT':>7}  |  {'DetT':>7} |  {'LM':>7} |  {'Cls':>7} |  {'Rec':>7} |  {'Over':>7} |  {'Total':>8}")
    print("-" * num_dashes)

    for img_path in image_files:
        rel_path = os.path.relpath(img_path, args.image_folder)
        rel_dir  = os.path.dirname(rel_path)
        target_output_dir = os.path.join(args.output_folder, rel_dir)
        os.makedirs(target_output_dir, exist_ok=True)

        img_name = os.path.basename(img_path)

        res = pipeline.process_single_image(img_path, target_output_dir)

        if not res.get("read_ok"):
            continue

        face_count    = res["faces_processed"]
        pipe_time     = res["total_time"]
        buffer_time   = res["buffer_time"]
        det_time      = res["det_time"]
        lm_time       = res["lm_time"]
        cls_time      = res["cls_time"]
        rec_time      = res["rec_time"]
        overhead_time = res["overhead_time"]
        buf_faces     = res["buffer_face_count"]
        rfb_faces     = res["rfb_confirmed"]
        non_face      = res["non_face_count"]
        mask_face     = res["mask_face_count"]
        clear_face    = res["clear_face_count"]
        face_details  = res["face_details"]

        # Accumulate
        total_images_processed += 1
        sum_overhead_time      += overhead_time
        total_faces_found      += face_count
        sum_pipeline_time      += pipe_time
        sum_buffer_time        += buffer_time
        sum_det_time           += det_time
        sum_lm_time            += lm_time
        sum_cls_time           += cls_time
        sum_rec_time           += rec_time
        total_buffer_inv       += res["buffer_inv"]
        total_det_inv          += res["det_inv"]
        total_lm_inv           += res["lm_inv"]
        total_cls_inv          += res["cls_inv"]
        total_rec_inv          += res["rec_inv"]
        total_buffer_faces     += buf_faces
        total_rfb_confirmed    += rfb_faces
        total_non_face         += non_face
        total_mask_face        += mask_face
        total_clear_face       += clear_face
        all_face_outcomes.extend(face_details)

        # Per-image log row
        print(f"{img_name[:20]:<20} |{buf_faces:>3} ->{rfb_faces:>2} | "
            f"{non_face:>3} {mask_face:>4} {clear_face:>4} | "
            f"{buffer_time*1000:>6.1f}ms | {det_time*1000:>6.1f}ms | "
            f"{lm_time*1000:>6.1f}ms | {cls_time*1000:>6.1f}ms | "
            f"{rec_time*1000:>6.1f}ms | {overhead_time*1000:>6.1f}ms | {pipe_time*1000:>7.1f}ms")

        # Per-image CSV row (mirrors the terminal table; times in ms)
        per_image_writer.writerow({
            "image": img_name, "rel_path": rel_path,
            "buffer_faces": buf_faces, "rfb_confirmed": rfb_faces,
            "non_face": non_face, "mask_face": mask_face, "clear_face": clear_face,
            "buffer_time_ms": round(buffer_time * 1000, 3),
            "rfb_det_time_ms": round(det_time * 1000, 3),
            "landmark_time_ms": round(lm_time * 1000, 3),
            "classifier_time_ms": round(cls_time * 1000, 3),
            "recognition_time_ms": round(rec_time * 1000, 3),
            "overhead_ms": round(overhead_time * 1000, 3),
            "total_ms": round(pipe_time * 1000, 3),
            "buffer_inv": res["buffer_inv"], "rfb_det_inv": res["det_inv"],
            "landmark_inv": res["lm_inv"], "classifier_inv": res["cls_inv"],
            "recognition_inv": res["rec_inv"],
        })

        # Per-face CSV rows (classifier output + outcome)
        for fd in face_details:
            per_face_writer.writerow({
                "face_name": fd["face_name"], "source_image": fd["source_image"],
                "outcome": fd["outcome"],
                "face_prediction": fd["face_prediction"],
                "mask_prediction": fd["mask_prediction"],
                "face_only_prob": (round(fd["face_only_prob"], 6) if fd["face_only_prob"] != "" else ""),
                "non_face_prob": (round(fd["non_face_prob"], 6) if fd["non_face_prob"] != "" else ""),
                "mask_prob": (round(fd["mask_prob"], 6) if fd["mask_prob"] != "" else ""),
                "non_mask_prob": (round(fd["non_mask_prob"], 6) if fd["non_mask_prob"] != "" else ""),
                "rfb_ran": fd["rfb_ran"], "rfb_confirmed": fd["rfb_confirmed"],
                "embedding_generated": fd["embedding_generated"],
            })

    # Close CSV file handles now that all per-image/per-face rows are written.
    per_image_file.close()
    per_face_file.close()

    # --- FINAL REPORT ---
    if total_images_processed > 0:
        n_img  = total_images_processed

        # Per-call averages divide each model's summed time by the number of times
        # that model was ACTUALLY invoked (not by face/box counts, which over- or
        # under-count for models that run multiple times — or zero times — per face).
        avg_pipe_time   = (sum_pipeline_time / n_img) * 1000
        avg_buffer_time = (sum_buffer_time / max(total_buffer_inv, 1)) * 1000
        avg_det_time    = (sum_det_time    / max(total_det_inv,    1)) * 1000
        avg_lm_time     = (sum_lm_time     / max(total_lm_inv,     1)) * 1000
        avg_cls_time    = (sum_cls_time    / max(total_cls_inv,    1)) * 1000
        avg_rec_time    = (sum_rec_time    / max(total_rec_inv,    1)) * 1000

        n_buf  = max(total_buffer_faces, 1)
        avg_overhead_time = (sum_overhead_time / n_img) * 1000
        # Embeddings are only generated for classifier-accepted faces that RFB
        # also confirmed (rec_inv counts the actual recognition-model runs).
        # NOTE: total_mask_face + total_clear_face counts CLASSIFIER outcomes,
        # which is larger because it includes faces RFB later rejected (NoRFB).
        total_embeddings = total_rec_inv

        print("\n" + "=" * 70)
        print("  SEQUENTIAL PIPELINE BENCHMARK RESULTS (Buffer + ProductionCrop)")
        print("=" * 70)
        print(f"  Total Images Processed       : {total_images_processed}")
        print(f"  Total Faces Extracted        : {total_faces_found}")
        print("-" * 70)
        print("  DETECTION FUNNEL:")
        print(f"    Buffer detections  (total) : {total_buffer_faces}")
        print(f"    -> Classifier runs on every buffer detection (via production_cropping)")
        print(f"    RFB confirmed for recog    : {total_rfb_confirmed} "
              f"(only on classifier-accepted faces)")
        print("-" * 70)
        print("  CLASSIFICATION BREAKDOWN (of buffer detections):")
        print(f"    Non-Face  → skipped        : {total_non_face:>5}  ({total_non_face  / n_buf * 100:.1f}%)")
        print(f"    Mask-Face → MaskNet        : {total_mask_face:>5}  ({total_mask_face / n_buf * 100:.1f}%)")
        print(f"    Clear-Face→ ClearFR        : {total_clear_face:>5}  ({total_clear_face/ n_buf * 100:.1f}%)")
        print(f"    Total embeddings generated : {total_embeddings}")
        print("-" * 70)
        print("  AVERAGE PURE INFERENCE TIMES (per model call):")
        print(f"    Buffer Detector ({total_buffer_inv:>4} calls): {avg_buffer_time:>8.2f} ms")
        print(f"    RFB Detector    ({total_det_inv:>4} calls): {avg_det_time:>8.2f} ms")
        print(f"    Landmark        ({total_lm_inv:>4} calls): {avg_lm_time:>8.2f} ms")
        print(f"    Classifier      ({total_cls_inv:>4} calls): {avg_cls_time:>8.2f} ms")
        print(f"    Recognition     ({total_rec_inv:>4} calls): {avg_rec_time:>8.2f} ms")
        print("-" * 70)
        print("  PIPELINE SUMMARY:")
        print(f"    Avg Total Time  / Image    : {avg_pipe_time:>8.2f} ms")
        print(f"    Avg Overhead    / Image    : {avg_overhead_time:>8.2f} ms  (CV2 ops, I/O, Python)")
        print(f"    Effective FPS              : {total_images_processed / sum_pipeline_time:>8.2f}")
        print("=" * 70)
        print("\n  FACE-LEVEL OUTCOME ASSOCIATION:")
        print(f"  {'Crop Name':<40} {'Outcome'}")
        print(f"  {'-'*40} {'-'*12}")
        for fd in all_face_outcomes:
            print(f"  {fd['face_name']:<40} {fd['outcome']}")
        print("=" * 70)

        # --- SUMMARY CSV (the final aggregate report as metric/value rows) ---
        summary_rows = [
            ("total_images_processed", total_images_processed),
            ("total_faces_extracted", total_faces_found),
            ("buffer_detections_total", total_buffer_faces),
            ("rfb_confirmed_for_recog", total_rfb_confirmed),
            ("non_face_count", total_non_face),
            ("mask_face_count", total_mask_face),
            ("clear_face_count", total_clear_face),
            ("total_embeddings_generated", total_embeddings),
            ("buffer_detector_calls", total_buffer_inv),
            ("rfb_detector_calls", total_det_inv),
            ("landmark_calls", total_lm_inv),
            ("classifier_calls", total_cls_inv),
            ("recognition_calls", total_rec_inv),
            ("avg_buffer_detector_ms_per_call", round(avg_buffer_time, 3)),
            ("avg_rfb_detector_ms_per_call", round(avg_det_time, 3)),
            ("avg_landmark_ms_per_call", round(avg_lm_time, 3)),
            ("avg_classifier_ms_per_call", round(avg_cls_time, 3)),
            ("avg_recognition_ms_per_call", round(avg_rec_time, 3)),
            ("avg_total_ms_per_image", round(avg_pipe_time, 3)),
            ("avg_overhead_ms_per_image", round(avg_overhead_time, 3)),
            ("effective_fps", round(total_images_processed / sum_pipeline_time, 3)),
        ]
        with open(summary_csv_path, "w", newline="", encoding="utf-8") as sf:
            w = csv.writer(sf)
            w.writerow(["metric", "value"])
            w.writerows(summary_rows)

        print(f"\n[INFO] CSV written -> {per_image_csv_path}")
        print(f"[INFO] CSV written -> {per_face_csv_path}")
        print(f"[INFO] CSV written -> {summary_csv_path}")

        if args.html_report:
            write_html_report(args.output_folder, all_face_outcomes,
                              total_rfb_confirmed, total_non_face,
                              total_mask_face, total_clear_face)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_folder', type=str, required=True)
    parser.add_argument('--output_folder', type=str, default='output')
    parser.add_argument('--buffer_detector', type=str, default='onnx_models/model_face_v2.onnx')
    parser.add_argument('--face_detector', type=str, default='onnx_models/RFB_finetuned_with_postprocessing.onnx')
    parser.add_argument('--landmark', type=str, default='onnx_models/landmark_model.onnx')
    parser.add_argument('--classifier', type=str,
                        default='onnx_models/v2_light_weight_detector_after_encode.onnx')
    parser.add_argument('--clearface_recognition', type=str, default='onnx_models/clearFace_recognition.onnx')
    parser.add_argument('--maskface_recognition', type=str, default='onnx_models/maskedFace_recognition.onnx')
    parser.add_argument('--save_intermediate', action="store_true", help="Save output of intermediate steps")
    parser.add_argument('--html_report', action="store_true",
                        help="Write report.html grouping every face by classification outcome (Non-Face / MaskNet / ClearFR)")
    args = parser.parse_args()

    process_directory(args)
