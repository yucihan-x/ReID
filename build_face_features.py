"""
CLI tool to extract and save face features from identity database
Run this once to pre-compute features for fast face recognition
"""

import os
import sys
import pickle
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from reid.models import SCRFD, ArcFace

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def plot_face_detections(detection_results: List[Dict], output_path: str):
    """
    Plot face detection results in a grid layout.

    Args:
        detection_results: List of dicts with 'image', 'identity', 'bbox', 'success'
        output_path: Path to save the plot
    """
    num_images = len(detection_results)
    cols = 5
    rows = (num_images + cols - 1) // cols

    fig = plt.figure(figsize=(20, rows * 4))
    gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.3, wspace=0.2)
    fig.suptitle("Face Detection Results", fontsize=16, fontweight="bold")

    for idx, result in enumerate(detection_results):
        row = idx // cols
        col = idx % cols
        ax = fig.add_subplot(gs[row, col])

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(result['image'], cv2.COLOR_BGR2RGB)
        ax.imshow(image_rgb)

        # Draw bounding box if face detected
        if result['bbox'] is not None:
            x1, y1, x2, y2 = result['bbox'][:4]
            rect = plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor='green' if result['success'] else 'red',
                facecolor='none',
            )
            ax.add_patch(rect)

        # Set title with color coding
        color = 'green' if result['success'] else 'red'
        status = "✓" if result['success'] else "✗"
        ax.set_title(
            f"{status} {result['identity']}",
            fontsize=10,
            color=color,
            fontweight="bold",
        )
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"✓ Face detection plot saved to: {output_path}")
    plt.close()


def extract_face_features(
    face_data_path: str,
    detector,
    recognizer,
    output_path: str = "./database/face_features.pkl",
    plot_detections: bool = True,
) -> Tuple[int, int]:
    """
    Extract face features from identity database and save to file.

    Args:
        face_data_path: Path to directory containing face images (filename = identity name)
        detector: SCRFD detector instance
        recognizer: ArcFace recognizer instance
        output_path: Path to save extracted features
        plot_detections: Whether to plot face detection results

    Returns:
        (total_faces, successful_extractions)
    """
    face_data_dir = Path(face_data_path)

    if not face_data_dir.exists():
        logger.error(f"Face data directory not found: {face_data_path}")
        return 0, 0

    logger.info(f"Extracting face features from: {face_data_path}")

    # Get all image files
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(face_data_dir.glob(f"*{ext}"))
        image_files.extend(face_data_dir.glob(f"*{ext.upper()}"))

    logger.info(f"Found {len(image_files)} face images")

    # Extract features
    features_dict = {}
    successful = 0
    failed = 0
    detection_results = []  # For visualization

    for img_path in image_files:
        # Extract identity name from filename (without extension)
        identity = img_path.stem

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            logger.warning(f"Could not read image: {img_path.name}")
            failed += 1
            continue

        # Detect face
        bboxes, kpss = detector.detect(image)

        if len(bboxes) == 0:
            logger.warning(f"No face detected in: {img_path.name}")
            failed += 1
            detection_results.append({
                'image': image,
                'identity': identity,
                'bbox': None,
                'success': False
            })
            continue

        # Extract feature from first detected face
        try:
            embedding = recognizer.get_embedding(image, kpss[0])
            features_dict[identity] = embedding
            successful += 1
            logger.info(f"✓ Extracted feature for: {identity}")

            detection_results.append({
                'image': image,
                'identity': identity,
                'bbox': bboxes[0],
                'success': True
            })
        except Exception as e:
            logger.error(f"Failed to extract feature for {img_path.name}: {e}")
            failed += 1
            detection_results.append({
                'image': image,
                'identity': identity,
                'bbox': bboxes[0] if len(bboxes) > 0 else None,
                'success': False
            })

    # Save features to file
    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(features_dict, f)

    logger.info(f"✓ Saved {successful} face features to: {output_path}")
    logger.info(f"  - Successful: {successful}")
    logger.info(f"  - Failed: {failed}")

    # Plot detection results
    if plot_detections and detection_results:
        plot_path = os.path.join(os.path.dirname(output_path), "face_detections.png")
        plot_face_detections(detection_results, plot_path)

    return len(image_files), successful


def main():
    parser = argparse.ArgumentParser(
        description="Build Face Feature Database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--face-data",
        type=str,
        default="ubi_face",
        help="Path to face identity data directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./database/face_features.pkl",
        help="Output path for extracted features",
    )
    parser.add_argument(
        "--det-weight",
        type=str,
        default="./reid/weights/det_2.5g.onnx",
        help="SCRFD detection weight path",
    )
    parser.add_argument(
        "--rec-weight",
        type=str,
        default="./reid/weights/w600k_mbf.onnx",
        help="ArcFace recognition weight path",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        default=True,
        help="Use GPU acceleration",
    )
    parser.add_argument(
        "--confidence-thresh",
        type=float,
        default=0.6,
        help="Face detection confidence threshold",
    )

    args = parser.parse_args()

    try:
        logger.info("=" * 70)
        logger.info("Face Feature Database Builder")
        logger.info("=" * 70)

        # Load models
        logger.info("Loading models...")
        detector = SCRFD(
            args.det_weight,
            input_size=(640, 640),
            conf_thres=args.confidence_thresh,
            use_gpu=args.use_gpu,
        )
        recognizer = ArcFace(args.rec_weight, use_gpu=args.use_gpu)
        logger.info("✓ Models loaded successfully")

        # Extract features
        total, successful = extract_face_features(
            face_data_path=args.face_data,
            detector=detector,
            recognizer=recognizer,
            output_path=args.output,
        )

        logger.info("=" * 70)
        logger.info(f"Feature extraction complete!")
        logger.info(f"Total images: {total}")
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {total - successful}")
        logger.info(f"Output saved to: {args.output}")
        logger.info("=" * 70)

        return 0 if successful > 0 else 1

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
