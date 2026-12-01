"""
Pseudocode (illustrative, not runnable) — Stage 2:
38-dimensional interpretable geometric feature extraction from facial keypoints.

Reference: Section "Multi-Source Facial Feature Extraction and Recognition".
All quantities are normalized by face width w_f or face height h_f so that
imaging distance and resolution are canceled out.
"""

def extract_38_features(kp):
    # kp: 468 x 2 facial keypoints from FaceMesh
    w_f, h_f = face_width(kp), face_height(kp)
    w_e = eye_width(kp)                                 # inner-to-outer canthus
    f = []                                              # 38-D feature vector

    # --- Eye aspect ratio (EAR) ---
    # EAR = d(p_t, p_b) / w_e, where p_t / p_b are upper/lower eyelid midpoints.
    ear_L = dist(lid_mid(kp, "upper", "L"), lid_mid(kp, "lower", "L")) / w_e
    ear_R = dist(lid_mid(kp, "upper", "R"), lid_mid(kp, "lower", "R")) / w_e
    f += [ear_L, ear_R, abs(ear_L - ear_R)]             # opening + asymmetry

    # --- Mouth aspect ratio (MAR) ---
    # MAR = d(p_um, p_lm) / w_f
    mar = dist(lip_mid(kp, "upper"), lip_mid(kp, "lower")) / w_f
    f.append(mar)
    f.append(mouth_corner_distance(kp) / w_f)           # mouth width

    # --- Head-pose geometric offsets ---
    # delta_x = (x_nose - x_cheek_mid) / w_f   (yaw)
    # delta_y = (y_nose - y_forehead_chin_mid) / h_f  (pitch)
    f.append((kp.nose.x - cheek_mid(kp).x) / w_f)
    f.append((kp.nose.y - forehead_chin_mid(kp).y) / h_f)

    # --- Head-pose Euler angles from PnP ---
    # (Pitch, Yaw, Roll) = Omega(PnP(p_{1:6}, M_3D))
    # p_{1:6}: two outer canthi, nose tip, two mouth corners; M_3D: standard 3D face.
    # Camera intrinsics approx.: focal = 2*h_f, principal point = box center.
    pitch, yaw, roll = euler_from_pnp(kp, M_3D, focal=2 * h_f)
    f += [pitch, yaw, roll]

    # --- Gaze ---
    # e_x = (x_iris - x_canthus_mid) / w_e ; e_y analogous.
    # Mean gaze g = (e_L + e_R) / 2.
    e_L = iris_offset(kp, "L", w_e)                     # (ex, ey)
    e_R = iris_offset(kp, "R", w_e)
    f += [e_L[0], e_L[1], e_R[0], e_R[1]]
    f += [(e_L[0] + e_R[0]) / 2, (e_L[1] + e_R[1]) / 2]

    # --- Structure proportions (normalized distances rho_{a,b} = d(p_a,p_b)/s_f) ---
    f.append(jaw_width(kp) / w_f)
    f.append(dist(kp.nose, kp.chin) / h_f)
    f.append(dist(kp.mouth, kp.chin) / h_f)
    f.append(dist(kp.forehead, kp.nose) / h_f)
    f.append(dist(kp.eye, kp.chin) / h_f)
    f.append(outer_canthus_span(kp) / w_f)
    f.append(w_e / w_f)
    f.append(w_f / h_f)                                 # face aspect ratio

    # --- Position ---
    # centroid (2), face-to-image ratio r = w_f/W and r^2 (2), vertical span (1)
    c = keypoint_centroid(kp)                           # normalized image coords
    r = w_f / W
    f += [c.x, c.y, r, r * r, (kp.ymax - kp.ymin) / H]

    # --- Brow group ---
    f += [brow_eye_distance(kp, "L") / h_f,
          brow_eye_distance(kp, "R") / h_f,
          brow_eye_mean(kp) / h_f]

    # --- Eyelid vertical openings (complement EAR) ---
    f += [vertical_lid_opening(kp, "L") / h_f,
          vertical_lid_opening(kp, "R") / h_f]

    # --- Mouth-corner lift ---
    f.append((corner_mid_y(kp) - lip_mid_y(kp)) / h_f)

    # --- Shape statistics ---
    # sigma_asym = mean|x_i - x_c| / w_f
    # sigma_sp   = std ||p_i - p_centroid|| / w_f
    f.append(mean_abs_x_deviation(kp, cheek_mid(kp).x) / w_f)
    f.append(std_radial_distance(kp, keypoint_centroid(kp)) / w_f)

    assert len(f) == 38
    return normalize_scale(f)                           # z-score fitted on training folds
