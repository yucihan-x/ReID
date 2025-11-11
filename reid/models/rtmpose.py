"""
RTMPose wrapper for person pose estimation using rtmlib
Extracts 5 uniformly distributed keypoints for appearance-based re-identification
"""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class RTMPose:
    """RTMPose wrapper for extracting body keypoints using rtmlib"""

    # COCO keypoint indices for uniformly distributed points
    # These 5 keypoints are used as kpss for ArcFace appearance-based matching
    # 0: nose, 5: left_shoulder, 6: right_shoulder, 13: left_knee, 14: right_knee
    SELECTED_KEYPOINTS = [0, 5, 6, 13, 14]

    def __init__(self, mode: str = 'lightweight', device: str = 'cuda'):
        """
        Initialize RTMPose model using rtmlib.

        Args:
            mode: Model mode (default: 'lightweight')
                  Options: 'performance' (best accuracy, slower),
                           'balanced' (good balance),
                           'lightweight' (fastest, lower accuracy)
            device: Device to run inference ('cuda' or 'cpu')
        """
        self.mode = mode
        self.device = device
        self.body_model = None

        try:
            from rtmlib import Body

            # Initialize Body model with specified mode and device
            # backend='onnxruntime' is default and works well with GPU
            self.body_model = Body(
                mode=mode,
                backend='onnxruntime',
                device=device
            )
            logger.info(f"✓ RTMPose initialized: mode={mode}, device={device}")
        except ImportError:
            logger.error("rtmlib not installed. Install with: pip install rtmlib")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize RTMPose: {e}")
            raise

    def detect(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect pose and extract 5 uniformly distributed keypoints.

        Args:
            image: Input image (BGR format from cv2)

        Returns:
            5x2 array of keypoints (nose, left_shoulder, right_shoulder, left_knee, right_knee)
            or None if no person detected
        """
        if self.body_model is None:
            logger.error("RTMPose not initialized")
            return None

        try:
            # Run inference - returns (keypoints, scores)
            # keypoints shape: (num_persons, 17, 2)
            # scores shape: (num_persons, 17)
            keypoints, scores = self.body_model(image)

            if keypoints is None or len(keypoints) == 0:
                logger.debug("No person detected by RTMPose")
                return None

            # Get first person's keypoints
            person_keypoints = keypoints[0]  # (17, 2)
            person_scores = scores[0]  # (17,)

            # Extract 5 selected keypoints with confidence check
            selected_kps = []
            for idx in self.SELECTED_KEYPOINTS:
                kp = person_keypoints[idx]
                score = person_scores[idx]

                # Only use keypoint if confidence > 0.3
                if score > 0.3:
                    selected_kps.append([kp[0], kp[1]])
                else:
                    # If keypoint not confident, return None
                    logger.debug(f"Low confidence for keypoint {idx}: {score}")
                    return None

            if len(selected_kps) == 5:
                return np.array(selected_kps, dtype=np.float32)
            else:
                return None

        except Exception as e:
            logger.debug(f"RTMPose detection failed: {e}")
            return None

    def detect_all_keypoints(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect pose and extract ALL 17 COCO keypoints with confidence scores.
        Used for KPR (Keypoint Promptable Re-identification).

        Args:
            image: Input image (BGR format from cv2)

        Returns:
            17x3 array of keypoints (x, y, confidence) in COCO format
            or None if no person detected
        """
        if self.body_model is None:
            logger.error("RTMPose not initialized")
            return None

        try:
            # Run inference - returns (keypoints, scores)
            # keypoints shape: (num_persons, 17, 2)
            # scores shape: (num_persons, 17)
            keypoints, scores = self.body_model(image)

            if keypoints is None or len(keypoints) == 0:
                logger.debug("No person detected by RTMPose")
                return None

            # Get first person's keypoints
            person_keypoints = keypoints[0]  # (17, 2)
            person_scores = scores[0]  # (17,)

            # Get image dimensions for coordinate clipping
            img_height, img_width = image.shape[:2]

            # Combine into (17, 3) array: [x, y, confidence]
            # Clip coordinates to image bounds to avoid out-of-bounds errors in downstream processing
            all_keypoints_xyc = np.zeros((17, 3), dtype=np.float32)
            for i in range(17):
                # Clip x to [0, img_width - 1]
                all_keypoints_xyc[i, 0] = np.clip(person_keypoints[i, 0], 0, img_width - 1)
                # Clip y to [0, img_height - 1]
                all_keypoints_xyc[i, 1] = np.clip(person_keypoints[i, 1], 0, img_height - 1)
                # Confidence score
                all_keypoints_xyc[i, 2] = person_scores[i]

            return all_keypoints_xyc

        except Exception as e:
            logger.debug(f"RTMPose detection failed: {e}")
            return None
