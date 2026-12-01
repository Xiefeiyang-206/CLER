"""
Pseudocode (illustrative, not runnable) — Stage 1:
Far-field face detection and alignment via cascade-constrained block scanning.

Reference: Section "Far-Field Face Detection and Alignment via Cascade-Constrained
Block Scanning" of the paper.
"""

def detect_and_align(frame, yolov8n_face, facemesh):
    # Step 1: fast candidate generation. YOLOv8n-Face (pretrained on WIDERFACE,
    # 3.0M params, 12.1MB) outputs face boxes and rejects face-free regions,
    # avoiding brute-force full-frame blocking.
    candidates = yolov8n_face.predict(frame)          # list of boxes

    all_keypoints = []
    for box in candidates:
        # Step 2: restrict scanning to a neighborhood expanded to 2x the box.
        # Sliding blocks: size 240x240 px, stride 80 px.
        neighbor = expand(box, factor=2.0)
        blocks = sliding_blocks(neighbor, size=240, stride=80)

        # Step 3: run FaceMesh on each valid block -> 468 2D keypoints.
        # Consistency check: face center must lie inside the candidate box
        # (10% relative margin); otherwise discard.
        for blk in blocks:
            kp = facemesh.predict(blk)                 # 468 x 2
            if kp is None:
                continue
            center = face_center(kp)
            if not inside_with_margin(center, box, margin=0.10):
                continue
            all_keypoints.append(kp)

        # Retry with 2x then 3x upsampling for extremely small faces that
        # failed to yield valid keypoints in the first pass.
        if no_valid_keypoints_for(box, all_keypoints):
            for scale in (2, 3):
                kp = facemesh.predict(upsample(neighbor, scale))
                if kp is not None and inside_with_margin(face_center(kp), box, 0.10):
                    all_keypoints.append(kp)
                    break

    # Step 4: merge duplicates across adjacent blocks by keypoint distance
    # and detection confidence; jointly suppress false detections using
    # confidence + candidate consistency + alignment quality.
    aligned = merge_and_deduplicate(all_keypoints)

    # This cascade reduces FaceMesh calls per frame from 242 (full-frame scan)
    # to ~164 while improving alignment recall for low-resolution far-field faces.
    return aligned                                     # list of (468 x 2) keypoint sets
