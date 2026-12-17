import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def click_points(img_bgr, n=4):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots()
    ax.imshow(img_rgb)
    ax.set_title("Click: right eye, left eye, nose tip, mouth center")
    pts = plt.ginput(n, timeout=0)
    plt.close(fig)

    return np.array(pts, dtype=np.float32)


def standardize_face(
    image_path,
    out_path,
    crop_size=500,
    eye_y=160,
    mouth_y=350,
    background_value=127
):
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    pts = click_points(img)
    right_eye, left_eye, nose, mouth = pts

    src_eye_center = (right_eye + left_eye) / 2
    src_mouth = mouth

    target_eye_center = np.array([crop_size / 2, eye_y], dtype=np.float32)
    target_mouth = np.array([crop_size / 2, mouth_y], dtype=np.float32)

    src_vec = src_mouth - src_eye_center
    dst_vec = target_mouth - target_eye_center

    src_len = np.linalg.norm(src_vec)
    dst_len = np.linalg.norm(dst_vec)

    if src_len == 0:
        raise ValueError("Eye center and mouth center are identical.")

    scale = dst_len / src_len

    src_angle = np.arctan2(src_vec[1], src_vec[0])
    dst_angle = np.arctan2(dst_vec[1], dst_vec[0])
    angle = np.degrees(dst_angle - src_angle)

    M = cv2.getRotationMatrix2D(tuple(src_eye_center), angle, scale)

    # move transformed eye center to target eye center
    transformed_eye = np.array([
        M[0, 0] * src_eye_center[0] + M[0, 1] * src_eye_center[1] + M[0, 2],
        M[1, 0] * src_eye_center[0] + M[1, 1] * src_eye_center[1] + M[1, 2]
    ])

    M[:, 2] += target_eye_center - transformed_eye

    standardized = cv2.warpAffine(
        img,
        M,
        (crop_size, crop_size),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(background_value, background_value, background_value)
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix.lower() in {".jpg", ".jpeg"}:
        cv2.imwrite(str(out_path), standardized, [cv2.IMWRITE_JPEG_QUALITY, 100])
    elif out_path.suffix.lower() == ".png":
        cv2.imwrite(str(out_path), standardized, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    else:
        cv2.imwrite(str(out_path), standardized)

    return standardized

def process_dataset(input_root, output_root):
    input_root = Path(input_root)
    output_root = Path(output_root)

    image_files = [
        f for f in input_root.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    ]

    print(f"Found {len(image_files)} images")

    for img_path in image_files:
        rel_path = img_path.relative_to(input_root)

        # PNG keeps color quality without compression artifacts
        out_path = output_root / rel_path.with_suffix(".png")

        print(f"Processing: {img_path}")

        try:
            standardize_face(img_path, out_path)

        except Exception as e:
            print(f"Failed: {img_path}")
            print(e)



if __name__ == "__main__":
    input_root = "./test_dataset/toedit"
    output_root = "./test_dataset/editted"
    process_dataset(input_root, output_root)