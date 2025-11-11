"""
Face / Appearance Re-identification System using SCRFD + ArcFace
Clean implementation focused on core Re-ID functionality
"""

# Setup GPU acceleration - Add cuDNN library path for ONNX Runtime
import os
import sys

# Check if cuDNN path is in LD_LIBRARY_PATH, restart with it if not
cudnn_path = os.path.expanduser("~/miniforge3/lib")
if os.path.exists(cudnn_path):
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if cudnn_path not in current_ld_path:
        # Re-execute with correct LD_LIBRARY_PATH
        new_ld_path = (
            f"{cudnn_path}:{current_ld_path}" if current_ld_path else cudnn_path
        )
        os.environ["LD_LIBRARY_PATH"] = new_ld_path
        # Restart the script with the new environment
        os.execv(sys.executable, [sys.executable] + sys.argv)
import cv2
import numpy as np
import warnings
import argparse
import logging
import time
from pathlib import Path
from typing import List, Dict

from reid.database import Database
from reid.models import SCRFD, ArcFace
from utils import (
    get_pose_keypoints,
    calculate_all_similarities,
    select_random_query_image,
    format_detection_result,
    print_reid_results,
    create_analysis_dashboard,
    build_database,
)

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Model weight profiles
WEIGHT_PROFILES = {
    "s": {
        "det_weight": "./reid/weights/det_500m.onnx",
        "rec_weight": "./reid/weights/w600k_mbf.onnx",
        "description": "Fast inference with lower accuracy",
    },
    "m": {
        "det_weight": "./reid/weights/det_2.5g.onnx",
        "rec_weight": "./reid/weights/w600k_mbf.onnx",
        "description": "Balanced speed and accuracy (recommended)",
    },
    "l": {
        "det_weight": "./reid/weights/det_10g.onnx",
        "rec_weight": "./reid/weights/w600k_r50.onnx",
        "description": "Highest accuracy with slower inference",
    },
}


class ReIdentification:
    """Re-identification using appearance features with GPU acceleration"""

    def __init__(
        self,
        dataset_path: str,
        det_weight: str,
        rec_weight: str,
        db_path: str = "./database/reid_database",
        similarity_thresh: float = 10,
        confidence_thresh: float = 0.7,
        max_images_per_person: int = 15,
        use_gpu: bool = True,
        appearance_matching: bool = True,
        face_reid: bool = False,
        use_face_recognition: bool = False,
        use_rtm_kpss: bool = False,
        use_kpr: bool = False,
        parallel_workers: int = 8,
        batch_size: int = 64,
        face_feature_path: str = "./database/face_features.pkl",
    ):
        self.dataset_path = Path(dataset_path)
        self.similarity_thresh = similarity_thresh
        self.confidence_thresh = confidence_thresh
        self.max_images_per_person = max_images_per_person
        self.use_gpu = use_gpu
        self.appearance_matching = appearance_matching
        self.face_reid = face_reid
        self.use_face_recognition = use_face_recognition
        self.use_rtm_kpss = use_rtm_kpss
        self.use_kpr = use_kpr
        self.parallel_workers = parallel_workers
        self.batch_size = batch_size
        self.face_feature_path = face_feature_path
        self._current_target = None

        logger.info("=" * 70)
        logger.info("STEP 2: Initializing Re-identification System")
        logger.info("=" * 70)

        # Load detection and recognition models
        try:
            self.detector = SCRFD(
                det_weight,
                input_size=(640, 640),
                conf_thres=confidence_thresh,
                use_gpu=use_gpu,
            )
            self.recognizer = ArcFace(rec_weight, use_gpu=use_gpu)
            logger.info(f"✓ SCRFD detector: {det_weight}")
            logger.info(f"✓ ArcFace recognizer: {rec_weight}")
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise

        # Initialize databases
        self.appearance_database = (
            Database(db_path=f"{db_path}_appearance", max_workers=4)
            if appearance_matching
            else None
        )
        self.face_database = (
            Database(db_path=f"{db_path}_face", max_workers=4) if face_reid else None
        )
        self.face_recognition_database = (
            Database(db_path=f"{db_path}_faceid", max_workers=4)
            if use_face_recognition
            else None
        )

        # Log which databases are initialized
        db_modes = []
        if appearance_matching:
            db_modes.append("Appearance ReID")
        if face_reid:
            db_modes.append("Face ReID")
        if use_face_recognition:
            db_modes.append("Face Recognition")
        logger.info(
            f"✓ Databases initialized: {', '.join(db_modes) if db_modes else 'None'}"
        )

        # Initialize RTMPose for pose estimation (only if appearance matching enabled and not using KPR)
        self.rtmpose = None
        if appearance_matching and use_rtm_kpss and not use_kpr:
            try:
                from reid.models import RTMPose

                self.rtmpose = RTMPose(
                    mode="lightweight", device="cuda" if use_gpu else "cpu"
                )
                logger.info(
                    "✓ RTMPose initialized (lightweight mode) for pose estimation"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize RTMPose: {e}")
                self.use_rtm_kpss = False

        # Initialize KPR for keypoint-promptable re-identification (only if appearance matching enabled)
        self.kpr_extractor = None
        if appearance_matching and use_kpr:
            try:
                import sys

                sys.path.insert(
                    0,
                    str(Path(__file__).parent / "kpr"),
                )
                from torchreid.scripts.builder import build_config
                from torchreid.tools.feature_extractor import KPRFeatureExtractor

                # Load KPR config with proper paths
                import os

                kpr_base_path = Path(__file__).parent / "kpr"
                kpr_config_path = (
                    kpr_base_path / "configs/kpr/imagenet/kpr_occ_posetrack_test.yaml"
                )

                # Change working directory temporarily to KPR base path so relative paths work
                original_cwd = os.getcwd()
                os.chdir(str(kpr_base_path))
                try:
                    kpr_cfg = build_config(config_path=str(kpr_config_path))
                    kpr_cfg.use_gpu = use_gpu
                finally:
                    os.chdir(original_cwd)

                # Initialize KPR feature extractor
                self.kpr_extractor = KPRFeatureExtractor(kpr_cfg)
                logger.info(
                    "✓ KPR initialized for keypoint-promptable appearance matching"
                )

                # Initialize RTMPose for keypoint extraction (KPR still needs keypoints)
                if not self.rtmpose:
                    from reid.models import RTMPose

                    self.rtmpose = RTMPose(
                        mode="lightweight", device="cuda" if use_gpu else "cpu"
                    )
                    logger.info("✓ RTMPose initialized for KPR keypoint extraction")
            except Exception as e:
                import traceback

                logger.error(f"Failed to initialize KPR: {e}")
                logger.debug(f"KPR initialization traceback:\n{traceback.format_exc()}")
                logger.warning("Falling back to ArcFace appearance matching")
                self.use_kpr = False

    def run_reid(self, image_path: str, max_candidates: int = 40) -> List[Dict]:
        """
        Run appearance/face re-identification on query image

        Args:
            image_path: Path to query image
            max_candidates: Max number of candidates in gallery

        Returns:
            List of detection results with similarities
        """
        # Build databases from gallery
        self._current_target, _ = build_database(
            self.appearance_database,
            self.face_database,
            self.face_recognition_database,
            self.dataset_path,
            self.detector,
            self.recognizer,
            image_path,
            max_candidates,
            self.max_images_per_person,
            self.appearance_matching,
            self.face_reid,
            self.use_face_recognition,
            self.use_rtm_kpss,
            self.parallel_workers,
            self.batch_size,
            self.use_gpu,
            face_feature_path=self.face_feature_path,
            rtmpose_model=self.rtmpose,
            use_kpr=self.use_kpr,
            kpr_extractor=self.kpr_extractor,
        )

        # Load query image
        query_image = cv2.imread(image_path)
        if query_image is None:
            logger.error(f"Could not read image: {image_path}")
            return []

        logger.info("=" * 70)
        logger.info("STEP 4: Query Feature Extraction")
        logger.info("=" * 70)
        logger.info(
            f"Query image: {Path(image_path).name} ({query_image.shape[1]}x{query_image.shape[0]})"
        )

        # Extract appearance keypoints (only if appearance matching is enabled)
        appearance_kps = None
        if self.appearance_matching:
            if self.use_kpr and self.rtmpose is not None:
                # For KPR: extract all 17 COCO keypoints with confidence
                logger.info("Extracting 17 COCO keypoints for KPR...")
                appearance_kps = self.rtmpose.detect_all_keypoints(query_image)
                if appearance_kps is None:
                    logger.warning(
                        "RTMPose detection failed - using zero keypoints for KPR"
                    )
                    appearance_kps = np.zeros((17, 3), dtype=np.float32)
            else:
                # For ArcFace: extract 5 selected keypoints (RTMPose or dummy)
                logger.info("Extracting appearance keypoints (RTMPose/dummy)...")
                appearance_kps = get_pose_keypoints(
                    query_image, self.rtmpose, self.use_rtm_kpss
                )

        # Detect faces for face-based matching (optional)
        bboxes, face_kpss = [], []
        if self.face_reid or self.use_face_recognition:
            logger.info("Detecting faces for face/faceid-based matching...")
            bboxes, face_kpss = self.detector.detect(query_image)
            if len(bboxes) > 0:
                logger.info(f"✓ Detected {len(bboxes)} face(s)")
            else:
                logger.warning(
                    "No faces detected - face/faceid database search will be skipped"
                )

        # Use full image bbox if no faces detected
        if len(bboxes) == 0:
            h, w = query_image.shape[:2]
            bboxes, face_kpss = [np.array([0, 0, w, h, 1.0])], [None]

        # Search databases and return results
        logger.info("=" * 70)
        logger.info("STEP 5: Database Search & Matching")
        logger.info("=" * 70)
        results = self._process_faces(query_image, bboxes, face_kpss, appearance_kps)
        logger.info("=" * 70)
        logger.info(f"✓ Matching complete: {len(results)} result(s)")
        logger.info("=" * 70)
        return results

    def get_database_stats(self) -> Dict:
        """Get database statistics"""

        def _get_db_size(db):
            return db.index.ntotal if db and hasattr(db, "index") else 0

        appearance_total = _get_db_size(self.appearance_database)
        face_total = _get_db_size(self.face_database)
        faceid_total = _get_db_size(self.face_recognition_database)

        # Extract unique identities from metadata
        identities = 0
        if hasattr(self.appearance_database, "metadata"):
            names = [
                meta["name"] if isinstance(meta, dict) else meta
                for meta in self.appearance_database.metadata
            ]
            identities = len(set(names))

        return {
            "appearance_db_size": appearance_total,
            "face_db_size": face_total,
            "faceid_db_size": faceid_total,
            "total_faces": appearance_total + face_total + faceid_total,
            "identities": identities,
            "embedding_size": getattr(self.appearance_database, "embedding_size", 512),
        }

    def _search_database(self, embedding, db, db_name):
        """Helper to search a database and log results"""
        name, sim, path = db.search(embedding, self.similarity_thresh)
        logger.info(f"  - {db_name}: {name} (sim={sim:.4f})")
        return name, sim, path

    def _process_faces(
        self, query_image, bboxes, face_kpss, appearance_kps
    ) -> List[Dict]:
        """Extract embeddings and search databases (appearance + optional face/faceid)"""
        results = []

        for i, bbox in enumerate(bboxes):
            try:
                # Initialize default values
                best_name, best_sim, best_path = "Unknown", 0.0, ""
                db_source = None
                all_similarities = {}

                # Search appearance database (only if appearance matching is enabled)
                if self.appearance_matching and self.appearance_database:
                    logger.info(f"Query {i + 1}: Searching appearance database...")

                    if self.use_kpr and self.kpr_extractor:
                        # Use KPR for appearance matching
                        import numpy as np

                        sample = {
                            "image": query_image,
                            "keypoints_xyc": appearance_kps
                            if appearance_kps is not None
                            else np.zeros((17, 3)),
                            "negative_kps": np.empty(
                                (0, 17, 3)
                            ),  # No negative keypoints (no other pedestrians)
                        }
                        _, embeddings, _, _ = self.kpr_extractor([sample])
                        # Use mean of part embeddings as overall embedding
                        appearance_embedding = (
                            embeddings[0].mean(dim=0).detach().cpu().numpy()
                        )
                    else:
                        # Use ArcFace for appearance matching (existing logic)
                        appearance_embedding = self.recognizer.get_embedding(
                            query_image, appearance_kps
                        )

                    best_name, best_sim, best_path = self._search_database(
                        appearance_embedding, self.appearance_database, "Appearance DB"
                    )
                    db_source = "appearance"
                    all_similarities["appearance"] = calculate_all_similarities(
                        appearance_embedding, self.appearance_database
                    )

                # Search face databases (if face detected)
                has_face = i < len(face_kpss) and face_kpss[i] is not None
                if has_face:
                    face_embedding = self.recognizer.get_embedding(
                        query_image, face_kpss[i]
                    )

                    if self.face_reid and self.face_database:
                        name, sim, path = self._search_database(
                            face_embedding, self.face_database, "Face DB"
                        )
                        if sim > best_sim:
                            best_name, best_sim, best_path, db_source = (
                                name,
                                sim,
                                path,
                                "face",
                            )
                        all_similarities["face"] = calculate_all_similarities(
                            face_embedding, self.face_database
                        )

                    if self.use_face_recognition and self.face_recognition_database:
                        name, sim, path = self._search_database(
                            face_embedding, self.face_recognition_database, "FaceID DB"
                        )
                        if sim > best_sim:
                            best_name, best_sim, best_path, db_source = (
                                name,
                                sim,
                                path,
                                "faceid",
                            )
                        all_similarities["faceid"] = calculate_all_similarities(
                            face_embedding, self.face_recognition_database
                        )

                # Format and store result
                result = format_detection_result(
                    i + 1,
                    best_name,
                    best_sim,
                    bbox,
                    self.similarity_thresh,
                    all_similarities,
                )
                result["db_source"] = db_source
                result["matched_image_path"] = best_path
                results.append(result)

                logger.info(
                    f"  ✓ Best match: {best_name} (sim={best_sim:.4f}) from {db_source}_db [{result['status']}]"
                )

            except Exception as e:
                logger.error(f"Error processing face {i + 1}: {e}")

        return results


def main():
    """Main entry point"""
    args = parse_arguments()

    try:
        start_time = time.time()

        # Select query image randomly
        query_image = select_random_query_image(args.dataset, seed=args.seed)

        # CRITICAL: Detect face in query image to determine matching strategy
        logger.info("=" * 70)
        logger.info("STEP 1: Analyzing Query Image")
        logger.info("=" * 70)

        query_img = cv2.imread(query_image)
        if query_img is None:
            logger.error(f"Could not load query image: {query_image}")
            return 1

        # Temporarily initialize detector for query face detection
        from reid.models import SCRFD

        temp_detector = SCRFD(
            args.det_weight,
            input_size=(640, 640),
            conf_thres=args.confidence_thresh,
            use_gpu=args.use_gpu,
        )

        query_bboxes, _ = temp_detector.detect(query_img)
        query_has_face = len(query_bboxes) > 0

        logger.info(f"Query Image: {Path(query_image).name}")
        logger.info(
            f"Face Detection: {'✓ FACE DETECTED' if query_has_face else '✗ NO FACE DETECTED'}"
        )

        # Apply override logic based on face detection
        original_appearance = args.appearance_reid
        original_face_reid = args.face_reid
        original_face_recognition = args.use_face_recognition

        if query_has_face:
            # Face detected: force enable face_reid, follow user args for others
            appearance_matching = args.appearance_reid
            face_reid = True  # Force enable when face detected
            use_face_recognition = args.use_face_recognition
            logger.info("Strategy: Forcing face_reid (face detected)")

            if not original_face_reid:
                logger.warning(
                    "  → Overriding --no-face-reid to --face-reid (face detected)"
                )
        else:
            # No face detected: force appearance matching, disable face modes
            appearance_matching = True  # Force enable
            face_reid = False  # Force disable
            use_face_recognition = False  # Force disable
            logger.info("Strategy: Forcing appearance matching (no face detected)")

            if not original_appearance:
                logger.warning(
                    "  → Overriding --no-appearance-reid to --appearance-reid (fallback)"
                )
            if original_face_reid:
                logger.warning(
                    "  → Overriding --face-reid to --no-face-reid (no face to match)"
                )
            if original_face_recognition:
                logger.warning(
                    "  → Overriding --use-face-recognition to disabled (no face to match)"
                )

        logger.info("Active Modes:")
        logger.info(
            f"  • Appearance ReID: {'✓ ENABLED' if appearance_matching else '✗ DISABLED'}"
        )
        logger.info(f"  • Face ReID: {'✓ ENABLED' if face_reid else '✗ DISABLED'}")
        logger.info(
            f"  • Face Recognition: {'✓ ENABLED' if use_face_recognition else '✗ DISABLED'}"
        )
        logger.info("=" * 70)

        # Initialize Re-ID system with overridden flags
        system = ReIdentification(
            dataset_path=args.dataset,
            det_weight=args.det_weight,
            rec_weight=args.rec_weight,
            db_path=args.db_path,
            similarity_thresh=args.similarity_thresh,
            confidence_thresh=args.confidence_thresh,
            max_images_per_person=args.max_images_per_person,
            use_gpu=args.use_gpu,
            appearance_matching=appearance_matching,
            face_reid=face_reid,
            use_face_recognition=use_face_recognition,
            use_rtm_kpss=args.use_rtm_kpss,
            use_kpr=args.use_kpr,
            parallel_workers=args.parallel_workers,
            batch_size=args.batch_size,
            face_feature_path=args.faceid_features,
        )

        # Run recognition and print results
        results = system.run_reid(query_image, max_candidates=args.max_candidates)
        print_reid_results(
            results=results,
            image_path=query_image,
            similarity_thresh=system.similarity_thresh,
            database_stats=system.get_database_stats(),
        )

        # Create visualization
        if results:
            logger.info("=" * 70)
            logger.info("STEP 6: Generating Visualization Dashboard")
            logger.info("=" * 70)
            create_analysis_dashboard(
                image_path=query_image,
                results=results,
                dataset_path=system.dataset_path,
                similarity_thresh=system.similarity_thresh,
                target_person_name=system._current_target or "Unknown",
                detector=system.detector,
                rtmpose_model=system.rtmpose,
                use_rtm_kpss=system.use_rtm_kpss,
                use_kpr=system.use_kpr,
                appearance_matching=appearance_matching,
            )
            logger.info("=" * 70)

        # Log total time
        logger.info("=" * 70)
        logger.info(f"✓ TOTAL EXECUTION TIME: {time.time() - start_time:.2f}s")
        logger.info("=" * 70)

        return 0

    except Exception as e:
        logger.error(f"System error: {e}")
        import traceback

        traceback.print_exc()
        return 1


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Re-identification System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Input
    parser.add_argument(
        "--dataset",
        type=str,
        default="./data/ubi_data",
        help="Dataset directory path for face re-id gallery, ubi_data / ms_data",
    )
    parser.add_argument(
        "--faceid-features",
        type=str,
        default="./database/face_features.pkl",
        help="Pre-extracted face features pickle file path for face recognition mode",
    )
    parser.add_argument(
        "--random-query",
        default=True,
        action="store_true",
        help="Randomly select query image from dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12,   # 12 face
        help="Random seed for reproducible query selection (only used with --random-query)",
    )

    # Model selection
    parser.add_argument(
        "--arcface-model",
        type=str,
        default="s",
        choices=["s", "m", "l"],
        help="ArcFace model type: s (fast), m (balanced), l (accurate) - default: m",
    )

    # Settings
    parser.add_argument(
        "--db-path",
        type=str,
        default="./database/reid_database",
        help="Database storage path",
    )
    parser.add_argument(
        "--similarity-thresh",
        type=float,
        default=1,
        help="Similarity threshold",
    )
    parser.add_argument(
        "--confidence-thresh",
        type=float,
        default=0.5,
        help="Face detection confidence threshold",
    )
    parser.add_argument(
        "--max-images-per-person",
        type=int,
        default=3,
        help="Max images per person",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=60,
        help="Max candidates",
    )

    # Recognition Settings
    parser.add_argument(
        "--appearance-reid",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable/disable appearance-based matching (body/clothing features)",
    )
    parser.add_argument(
        "--face-reid",
        action="store_true",
        default=False,
        help="Face Re-ID mode: Filter gallery to only images with faces, use face keypoints for matching",
    )
    parser.add_argument(
        "--use-face-recognition",
        action="store_true",
        default=False,
        help="Face Recognition mode: Match against registered face database with identity labels",
    )
    parser.add_argument(
        "--use-rtm-kpss",
        action="store_true",
        default=False,
        help="Use RTMPose keypoints instead of dummy keypoints for ArcFace appearance matching",
    )
    parser.add_argument(
        "--use-kpr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use KPR (Keypoint Promptable Re-identification) for appearance matching instead of ArcFace",
    )

    # GPU and Performance Settings
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        dest="use_gpu",
        default=True,
        help="Enable GPU acceleration",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=16,
        help="(Deprecated - ignored) Kept for backward compatibility",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size for GPU processing (larger is better, default: 64)",
    )

    args = parser.parse_args()

    # Apply model weights based on selected model type
    model_config = WEIGHT_PROFILES[args.arcface_model]
    args.det_weight = model_config["det_weight"]
    args.rec_weight = model_config["rec_weight"]
    logger.info(
        f"Using '{args.arcface_model}' ArcFace model: {model_config['description']}"
    )

    return args


if __name__ == "__main__":
    sys.exit(main())
