"""
Utility functions for Face Re-identification System
Includes data processing, visualization, and helper functions
"""

import random
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2
import numpy.typing as npt
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


# ============================================================================
# DATA PROCESSING FUNCTIONS
# ============================================================================


def get_image_files(directory: Path, max_images: Optional[int] = None) -> List[Path]:
    """Get image files from directory, randomly selecting if max_images exceeded."""
    image_files = []
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        image_files.extend(directory.glob(f"*{ext}"))
        image_files.extend(directory.glob(f"*{ext.upper()}"))

    if max_images and len(image_files) > max_images:
        random.shuffle(image_files)
        image_files = image_files[:max_images]

    return image_files


def select_candidates_with_target(
    all_dirs: List[Path], target_name: Optional[str], max_candidates: int
) -> List[Path]:
    """
    Select candidate directories with target person ALWAYS included

    Data Sampling Strategy:
    1. INCLUDE query person instance in candidates (guaranteed)
    2. EXCLUDE query image itself from candidate images (handled in build_database)

    Args:
        all_dirs: All available person directories
        target_name: Target person name to prioritize (MUST be included)
        max_candidates: Max number of candidates

    Returns:
        List of selected candidate directories (target always first if found)
    """
    target_dir = None
    other_dirs = []

    # Separate target directory from others
    for directory in all_dirs:
        if target_name and directory.name == target_name:
            target_dir = directory
        else:
            other_dirs.append(directory)

    # GUARANTEE target person is included in candidates
    if target_dir:
        selected = [target_dir]  # Target person ALWAYS included first
        random.shuffle(other_dirs)
        selected.extend(other_dirs[: max_candidates - 1])
    else:
        # Fallback: no target found, select randomly
        random.shuffle(all_dirs)
        selected = all_dirs[:max_candidates]

    return selected


def extract_target_from_path(image_path: str) -> Optional[str]:
    """Extract target person name from image path (parent directory name)."""
    try:
        path_parts = Path(image_path).parts
        return path_parts[-2] if len(path_parts) >= 2 else None
    except Exception:
        return None


def create_dummy_keypoints(image_shape: Tuple[int, int]) -> np.ndarray:
    """Create 5 dummy keypoints (corners + center) for appearance-based recognition."""
    h, w = image_shape[:2]

    # Distribute 5 points across image: 4 corners + center
    # Using margins (20% from edges) to avoid edge artifacts
    margin_x = w * 0.2
    margin_y = h * 0.2

    return np.array(
        [
            [margin_x, margin_y],  # Top-left
            [w - margin_x, margin_y],  # Top-right
            [w * 0.5, h * 0.5],  # Center
            [margin_x, h - margin_y],  # Bottom-left
            [w - margin_x, h - margin_y],  # Bottom-right
        ],
        dtype=np.float32,
    )


def get_pose_keypoints(
    image: np.ndarray, rtmpose_model=None, use_rtm: bool = False
) -> np.ndarray:
    """
    Get pose keypoints from RTMPose or fallback to dummy keypoints.

    Args:
        image: Input image
        rtmpose_model: RTMPose model instance (optional)
        use_rtm: Whether to try using RTMPose

    Returns:
        5x2 array of keypoints
    """
    if use_rtm and rtmpose_model is not None:
        kps = rtmpose_model.detect(image)
        if kps is not None:
            return kps

    # Fallback to dummy keypoints
    return create_dummy_keypoints(image.shape)


def load_image(image_path: str) -> Optional[npt.NDArray]:
    """Load image from path with error handling."""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.debug(f"Could not read image: {image_path}")
        return image
    except Exception as e:
        logger.debug(f"Error loading image {image_path}: {e}")
        return None


def calculate_all_similarities(
    query_embedding: np.ndarray, face_db, top_k: int = 100
) -> Dict[str, float]:
    """Calculate similarity scores for all candidates in database."""
    all_similarities = {}

    if not hasattr(face_db, "index") or not hasattr(face_db, "metadata"):
        return all_similarities

    if face_db.index.ntotal == 0:
        return all_similarities

    k = min(face_db.index.ntotal, top_k)
    query = np.array([query_embedding], dtype=np.float32)

    try:
        distances, indices = face_db.index.search(query, k)

        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(face_db.metadata):
                meta = face_db.metadata[idx]
                # Handle both old format (str) and new format (dict)
                if isinstance(meta, dict):
                    person_name = meta["name"]
                    image_path = meta.get("path", "")
                else:
                    person_name = meta
                    image_path = ""

                similarity = float(dist)

                # Store the best match for this person (with path)
                if (
                    person_name not in all_similarities
                    or similarity > all_similarities[person_name][0]
                ):
                    all_similarities[person_name] = (similarity, image_path)
    except Exception as e:
        logger.debug(f"Error calculating similarities: {e}")

    return all_similarities


def select_random_query_image(dataset_path: str, seed: int = None) -> str:
    """Randomly select a query image from dataset.

    Args:
        dataset_path: Path to dataset directory
        seed: Random seed for reproducibility (optional)
    """
    if seed is not None:
        random.seed(seed)

    dataset = Path(dataset_path)
    person_dirs = [
        d for d in dataset.iterdir() if d.is_dir() and not d.name.startswith(".")
    ]

    if not person_dirs:
        raise ValueError(f"No person directories found in {dataset_path}")

    random_person = random.choice(person_dirs)
    image_files = get_image_files(random_person)

    if not image_files:
        for person_dir in person_dirs:
            image_files = get_image_files(person_dir)
            if image_files:
                random_person = person_dir
                break

    if not image_files:
        raise ValueError(f"No images found in dataset {dataset_path}")

    random_image = random.choice(image_files)

    logger.info(f"Randomly selected query: {random_image}")
    logger.info(f"Target person: {random_person.name}")

    return str(random_image)


def build_database(
    appearance_db,
    face_db,
    face_recognition_db,
    dataset_path: Path,
    detector,
    recognizer,
    query_image_path: str,
    max_candidates: int,
    max_images_per_person: int,
    appearance_matching: bool = True,
    face_reid: bool = False,
    use_face_recognition: bool = False,
    use_rtm_kpss: bool = False,
    _parallel_workers: int = 8,
    batch_size: int = 64,
    use_gpu: bool = True,
    face_feature_path: str = "./database/face_features.pkl",
    rtmpose_model=None,
    use_kpr: bool = False,
    kpr_extractor=None,
) -> Tuple[str, int]:
    """
    Build separate appearance, face, and face-recognition databases.

    Three independent and decoupled database modes:
    1. appearance_matching=True: Build appearance_db with body/clothing features
       - Uses ArcFace with body keypoints (RTMPose/dummy) OR KPR with 17 COCO keypoints
       - Gallery: All images from dataset (EXCLUDES query image)

    2. face_reid=True: Build face_db with face features
       - Uses ArcFace with SCRFD face keypoints (5 facial landmarks)
       - Gallery: All images from dataset (prefers face keypoints, falls back to body keypoints)

    3. use_face_recognition=True: Load face_recognition_db from pre-extracted features
       - Uses pre-extracted face embeddings from pickle file
       - Gallery: Pre-registered labeled identities (not from dataset images)

    NOTE: Query face detection and mode override logic is handled in main() before calling this function.
    The flags passed here are already the final, overridden flags.

    Returns (target_name, total_embeddings_added)
    """
    import time

    # Load face recognition database if enabled (pre-extracted labeled identities)
    faceid_count = 0
    if use_face_recognition and face_feature_path and face_recognition_db:
        import pickle
        import os

        logger.info("Face Recognition mode: Loading pre-extracted identity features...")

        if not os.path.exists(face_feature_path):
            logger.warning(f"Feature file not found: {face_feature_path}")
            logger.warning("Run: python build_face_features.py --face-data ubi_face")
        else:
            # Load pickle file and add to face_recognition_db
            try:
                with open(face_feature_path, "rb") as f:
                    features_dict = pickle.load(f)
                logger.info(f"✓ Loaded {len(features_dict)} face features from pickle")

                # Add to face recognition database
                embeddings = list(features_dict.values())
                names = list(features_dict.keys())
                face_recognition_db.add_faces_batch(embeddings, names)
                faceid_count = len(embeddings)
                logger.info(f"✓ Face Recognition DB: {faceid_count} identities indexed")

            except Exception as e:
                logger.error(f"Failed to load features: {e}")

    # Extract target person
    target_name = extract_target_from_path(query_image_path)

    logger.info("=" * 70)
    logger.info("STEP 3: Building Gallery Databases")
    logger.info("=" * 70)
    logger.info(f"Target person: {target_name}")

    # Initialize RTMPose if needed for appearance keypoint extraction
    # Only initialize if not already provided by main()
    if rtmpose_model is None and use_rtm_kpss:
        try:
            from reid.models import RTMPose

            # rtmlib uses 'cuda' not 'cuda:0'
            rtmpose_model = RTMPose(
                mode="lightweight", device="cuda" if use_gpu else "cpu"
            )
            logger.info("✓ RTMPose initialized for extracting 5 keypoints for ArcFace")
        except Exception as e:
            logger.warning(f"Failed to initialize RTMPose: {e}, using dummy keypoints")
            use_rtm_kpss = False

    # Select candidates (query face detection is already handled in main())
    all_dirs = [
        d for d in dataset_path.iterdir() if d.is_dir() and not d.name.startswith(".")
    ]
    selected = select_candidates_with_target(all_dirs, target_name, max_candidates)

    # Verify target person id is included in candidates
    target_included = any(d.name == target_name for d in selected)
    logger.info(
        f"Selected {len(selected)}/{len(all_dirs)} candidates: {[d.name for d in selected]}"
    )
    logger.info(
        f"✓ Query person '{target_name}' included in candidates: {target_included}"
    )

    # Collect all gallery images with parallel I/O
    t1 = time.time()
    logger.info("Loading images from disk with parallel I/O...")
    from concurrent.futures import ThreadPoolExecutor as IOExecutor

    query_abs = str(Path(query_image_path).resolve())
    query_image_excluded = False

    # Collect all image paths (EXCLUDE query image but INCLUDE other images from query person)
    image_paths_with_names = []
    for person_dir in selected:
        image_files = get_image_files(person_dir, max_images_per_person)
        for img_path in image_files:
            img_abs = str(Path(img_path).resolve())
            # Skip the query image itself (but keep other images from same person)
            if img_abs == query_abs:
                query_image_excluded = True
                logger.info(
                    f"✓ Excluding query image from candidates: {Path(img_path).name}"
                )
                continue
            image_paths_with_names.append((img_path, person_dir.name))

    # Parallel image loading (I/O bound operation)
    def load_image_with_name(path_and_name):
        img_path, person_name = path_and_name
        image = load_image(str(img_path))
        return (image, person_name, str(img_path)) if image is not None else None

    all_images = []
    all_person_names = []
    all_image_paths = []  # Track image paths for database metadata

    with IOExecutor(max_workers=8) as executor:
        results = executor.map(load_image_with_name, image_paths_with_names)

        for result in results:
            if result is not None:
                image, person_name, img_path = result
                all_images.append(image)
                all_person_names.append(person_name)
                all_image_paths.append(img_path)

    t2 = time.time()
    logger.info(f"✓ Loaded {len(all_images)} images in {t2 - t1:.2f}s")

    # Extract keypoints and detect faces in gallery images
    t1 = time.time()
    logger.info("Extracting keypoints and detecting faces...")
    all_keypoints = []
    images_to_keep = []
    persons_to_keep = []
    paths_to_keep = []  # Track image paths
    images_with_faces = 0
    images_without_faces = 0

    # Face database (only used if face_reid=True)
    face_keypoints = []
    face_images_list = []
    face_persons_list = []
    face_paths_list = []  # Track face database image paths

    # Process in batches to reduce Python overhead
    batch_size_detection = 16
    for i in range(0, len(all_images), batch_size_detection):
        batch_images = all_images[i : i + batch_size_detection]
        batch_persons = all_person_names[i : i + batch_size_detection]
        batch_paths = all_image_paths[i : i + batch_size_detection]

        for image, person_name, img_path in zip(
            batch_images, batch_persons, batch_paths
        ):
            # Extract appearance keypoints based on matching mode
            if use_kpr and rtmpose_model is not None:
                # KPR: extract all 17 COCO keypoints with confidence
                pose_kps = rtmpose_model.detect_all_keypoints(image)
                if pose_kps is None:
                    pose_kps = np.zeros((17, 3), dtype=np.float32)
                # Also extract 5-point keypoints for face database fallback
                pose_kps_5x2 = get_pose_keypoints(image, rtmpose_model, use_rtm_kpss) if face_reid else None
            else:
                # ArcFace: extract 5 keypoints (RTMPose or dummy grid)
                pose_kps = get_pose_keypoints(image, rtmpose_model, use_rtm_kpss)
                pose_kps_5x2 = pose_kps

            all_keypoints.append(pose_kps)
            images_to_keep.append(image)
            persons_to_keep.append(person_name)
            paths_to_keep.append(img_path)

            # If face_reid enabled, detect faces and build face database
            if face_reid:
                _, kpss = detector.detect(image, max_num=1)
                if len(kpss) > 0:
                    images_with_faces += 1
                    face_keypoints.append(kpss[0])
                else:
                    images_without_faces += 1
                    # Fallback to appearance keypoints when no face detected
                    face_keypoints.append(pose_kps_5x2)

                # Add to face database
                face_images_list.append(image)
                face_persons_list.append(person_name)
                face_paths_list.append(img_path)

    t2 = time.time()
    logger.info(
        f"✓ Gallery processing completed in {t2 - t1:.2f}s ({len(all_images)} images processed)"
    )

    # Log gallery statistics
    keypoint_type = "RTMPose body keypoints" if use_rtm_kpss else "dummy grid keypoints"
    logger.info(
        f"  - Appearance keypoints: {len(images_to_keep)} images with {keypoint_type}"
    )

    if face_reid:
        logger.info(
            f"  - Face detection: {images_with_faces}/{len(all_images)} images with faces"
        )
        logger.info(
            f"  - Face database: {len(face_keypoints)} images ({images_with_faces} face kps, {images_without_faces} appearance kps)"
        )

    # Replace with filtered lists
    all_images = images_to_keep
    all_person_names = persons_to_keep
    all_image_paths = paths_to_keep

    # Count images per person
    image_count_per_person = {}
    for person_name in all_person_names:
        image_count_per_person[person_name] = (
            image_count_per_person.get(person_name, 0) + 1
        )

    # Extract embeddings and build databases
    total_faces = 0
    if appearance_matching and appearance_db:
        t1 = time.time()
        logger.info(f"Extracting appearance embeddings (batch_size={batch_size})...")

        if use_kpr and kpr_extractor:
            logger.info("Using KPR for appearance feature extraction...")
            embeddings_batch = []

            for img, kps in zip(all_images, all_keypoints):
                kps_to_use = kps if kps is not None else np.zeros((17, 3))
                sample = {
                    "image": img,
                    "keypoints_xyc": kps_to_use,
                    "negative_kps": np.empty((0, 17, 3)),
                }
                _, embeddings, _, _ = kpr_extractor([sample])
                # Use mean of part embeddings as overall embedding
                embedding = embeddings[0].mean(dim=0).detach().cpu().numpy()
                embeddings_batch.append(embedding)
        else:
            # Use ArcFace for appearance matching
            embeddings_batch = recognizer.get_embeddings_batch(
                all_images, all_keypoints, batch_size=batch_size
            )

        t2 = time.time()
        logger.info(f"✓ Appearance embedding extraction completed in {t2 - t1:.2f}s")

        # Add embeddings to appearance database
        t1 = time.time()
        total_faces = len(embeddings_batch)
        if embeddings_batch:
            appearance_db.add_faces_batch(
                embeddings_batch, all_person_names, all_image_paths
            )
        t2 = time.time()
        logger.info(f"✓ Appearance database indexing completed in {t2 - t1:.2f}s")

    # Extract face embeddings (only if face_reid is enabled)
    if face_reid and len(face_keypoints) > 0:
        t1 = time.time()
        logger.info(f"Extracting face embeddings (batch_size={batch_size})...")
        face_embeddings_batch = recognizer.get_embeddings_batch(
            face_images_list, face_keypoints, batch_size=batch_size
        )
        t2 = time.time()
        logger.info(f"✓ Face embedding extraction completed in {t2 - t1:.2f}s")

        # Add embeddings to face database
        t1 = time.time()
        if face_embeddings_batch:
            face_db.add_faces_batch(
                face_embeddings_batch, face_persons_list, face_paths_list
            )
            total_faces += len(face_embeddings_batch)
        t2 = time.time()
        logger.info(f"✓ Face database indexing completed in {t2 - t1:.2f}s")

    # Log per-person stats
    for person_name, count in image_count_per_person.items():
        if count > 0:
            logger.info(f"  ✓ {person_name}: {count} images")

    # Log database summary
    logger.info("=" * 70)
    logger.info("Database Building Summary:")
    logger.info(f"  • Gallery: {len(selected)} persons, {total_faces} total features")

    if appearance_matching:
        feature_type = "KPR" if use_kpr else "ArcFace"
        keypoint_type = "17 COCO keypoints" if use_kpr else ("RTMPose" if use_rtm_kpss else "dummy grid")
        logger.info(f"  • Appearance DB: {feature_type} with {keypoint_type}")

    if face_reid:
        logger.info("  • Face ReID DB: ArcFace with SCRFD face keypoints")

    if use_face_recognition:
        logger.info(f"  • Face Recognition DB: {faceid_count} pre-registered identities")

    if query_image_excluded:
        logger.info("  • Query image: EXCLUDED from databases")
    else:
        logger.warning("  • Query image: NOT in gallery (person may have only 1 image)")
    logger.info("=" * 70)

    # Update total with face recognition database
    total_faces += faceid_count

    # Save databases
    if appearance_matching and appearance_db:
        appearance_db.save()
    if face_reid and face_db:
        face_db.save()
    if use_face_recognition and face_recognition_db:
        face_recognition_db.save()

    return target_name, total_faces


def format_detection_result(
    face_id: int,
    name: str,
    similarity: float,
    bbox: np.ndarray,
    threshold: float,
    all_similarities: Dict[str, float],
) -> Dict:
    """Format detection result into dictionary."""
    status = "MATCH" if similarity > threshold else "BELOW_THRESHOLD"

    return {
        "face_id": face_id,
        "name": name,
        "similarity": similarity,
        "status": status,
        "bbox": bbox.tolist(),
        "confidence": float(bbox[4]) if len(bbox) > 4 else 1.0,
        "all_similarities": all_similarities,
    }


# ============================================================================
# OUTPUT AND VISUALIZATION FUNCTIONS
# ============================================================================


def _convert_db_to_sorted_list(db_dict):
    """Convert database dict {name: (similarity, path)} to sorted list [(name, (similarity, path))]"""
    if isinstance(db_dict, dict):
        return sorted(db_dict.items(), key=lambda x: x[1][0], reverse=True)
    return db_dict


def _load_matched_image(matched_path, person_name, dataset_path):
    """Load image from matched path with fallback to first image in folder"""
    if matched_path and Path(matched_path).exists():
        return load_image(matched_path)

    # Fallback to first image in folder
    person_dir = dataset_path / person_name
    if person_dir.exists():
        image_files = get_image_files(person_dir)
        if image_files:
            return load_image(str(image_files[0]))
    return None


def _draw_bbox(ax, bbox, color="cyan", linewidth=2):
    """Draw bounding box on matplotlib axes"""
    if len(bbox) >= 4:
        x1, y1, x2, y2 = bbox[:4]
        rect = plt.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)


def _draw_keypoints(ax, keypoints, color="yellow", radius=3, alpha=0.8):
    """Draw keypoints as circles on matplotlib axes"""
    if keypoints is not None:
        for kp in keypoints:
            x, y = kp[:2]
            circle = plt.Circle(
                (x, y), radius=radius, color=color, fill=True, alpha=alpha
            )
            ax.add_patch(circle)


def _draw_ranking_chart(
    ax,
    sorted_candidates,
    target_person_name,
    similarity_thresh,
    title,
    max_candidates=8,
):
    """Draw ranking bar chart for database results"""
    top_candidates = sorted_candidates[: min(max_candidates, len(sorted_candidates))]
    names = [name for name, _ in top_candidates]
    similarities = [sim_path[0] for _, sim_path in top_candidates]
    colors = [
        "lightgreen" if name == target_person_name else "lightcoral" for name in names
    ]

    bars = ax.bar(range(len(names)), similarities, color=colors)
    ax.set_xlabel("Candidates")
    ax.set_ylabel("Similarity Score")
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.axhline(
        y=similarity_thresh,
        color="red",
        linestyle="--",
        label=f"Threshold ({similarity_thresh})",
    )
    ax.legend()
    ax.grid(True, alpha=0.3)

    for bar, sim in zip(bars, similarities):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01,
            f"{sim:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )


def print_reid_results(
    results: List[Dict], image_path: str, similarity_thresh: float, database_stats: Dict
):
    """Print formatted Re-ID results."""
    if not results:
        print("\n" + "=" * 80)
        print("NO FACES DETECTED")
        print("=" * 80)
        return

    best_match = max(results, key=lambda x: x["similarity"])
    sorted_results = sorted(results, key=lambda x: x["similarity"], reverse=True)

    print("\n" + "=" * 80)
    print("RE-IDENTIFICATION RESULTS")
    print("=" * 80)
    print(f"Query: {Path(image_path).name}")
    print(f"Best Match: {best_match['name']} (similarity: {best_match['similarity']:.4f})")
    print(f"Database: {database_stats['total_faces']} features from {database_stats['identities']} identities")
    print(f"Threshold: {similarity_thresh}")
    print()
    print("TOP MATCHES:")
    print("-" * 80)

    for i, result in enumerate(sorted_results, 1):
        similarity = result.get("similarity")
        if similarity is None:
            continue  # Skip results with no similarity score
        symbol = "✓" if similarity > similarity_thresh else "✗"
        db_source = result.get("db_source", "unknown")
        print(f"  {i}. {result['name']:<20} {similarity:>6.4f}  [{db_source:>11}_db]  {symbol}")

    print("=" * 80)


def create_analysis_dashboard(
    image_path: str,
    results: List[Dict],
    dataset_path: Path,
    similarity_thresh: float,
    target_person_name: str,
    detector,
    rtmpose_model=None,
    use_rtm_kpss: bool = False,
    use_kpr: bool = False,
    appearance_matching: bool = True,
    output_path: str = "face_reid_analysis_scrfd_arcface.png",
):
    """Create analysis dashboard with multi-database visualizations."""
    if not results:
        logger.warning("No results to visualize")
        return

    # Load query image
    query_image = cv2.imread(image_path)
    if query_image is None:
        logger.error(f"Could not load image: {image_path}")
        return

    query_image_rgb = cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB)

    # Extract similarities from each database
    all_sims = results[0].get("all_similarities", {})
    has_face = "face" in all_sims
    has_faceid = "faceid" in all_sims

    # Get sorted candidates for each database
    appearance_sorted = all_sims.get("appearance", [])
    face_sorted = all_sims.get("face", []) if has_face else []
    faceid_sorted = all_sims.get("faceid", []) if has_faceid else []

    # Create figure with dynamic layout
    fig = plt.figure(figsize=(24, 16))
    gs = gridspec.GridSpec(4, 8, figure=fig, hspace=0.4, wspace=0.3)

    db_source = results[0].get("db_source", "appearance")
    fig.suptitle(
        f"Multi-Database Re-ID Analysis\nQuery: {Path(image_path).name} | Target: {target_person_name} | Best Match: {db_source}_db",
        fontsize=16,
        fontweight="bold",
    )

    # Extract query keypoints for visualization (only if appearance matching is enabled)
    query_keypoints = None
    if appearance_matching:
        if use_kpr and rtmpose_model is not None:
            # For KPR: extract all 17 COCO keypoints with confidence
            query_keypoints = rtmpose_model.detect_all_keypoints(query_image)
            if query_keypoints is None:
                # Fallback to zeros if detection fails
                query_keypoints = np.zeros((17, 3), dtype=np.float32)
        else:
            # For ArcFace: extract 5 selected keypoints (RTMPose or dummy)
            query_keypoints = get_pose_keypoints(query_image, rtmpose_model, use_rtm_kpss)

    # Add query image with keypoints (keypoints will be None if appearance matching is disabled)
    _add_query_image(fig, gs, query_image_rgb, results, image_path, query_keypoints)

    # Add ranking charts and candidate grids for each database
    _add_multidb_rankings_and_grids(
        fig,
        gs,
        appearance_sorted,
        face_sorted,
        faceid_sorted,
        target_person_name,
        similarity_thresh,
        dataset_path,
        detector,
        rtmpose_model,
        use_rtm_kpss,
        use_kpr,
    )

    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✓ Dashboard saved: {output_path}")
    plt.close()


def _add_query_image(
    fig, gs, query_image_rgb, results, image_path, query_keypoints=None
):
    """Add query image subplot with optional keypoints"""
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(query_image_rgb)
    ax.set_title(f"Query Image\n{Path(image_path).name}", fontweight="bold")
    ax.axis("off")

    # Draw bounding box if available
    if results and "bbox" in results[0]:
        _draw_bbox(ax, results[0]["bbox"], color="red")

    # Draw appearance keypoints if available
    _draw_keypoints(ax, query_keypoints)


def _add_placeholder(ax, idx, person_name, similarity, message, color):
    """Add placeholder text for missing images"""
    ax.text(
        0.5,
        0.5,
        f"#{idx + 1}\n{person_name}\n{similarity:.3f}\n{message}",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7),
    )
    ax.axis("off")


def _add_multidb_rankings_and_grids(
    fig,
    gs,
    appearance_sorted,
    face_sorted,
    faceid_sorted,
    target_person_name,
    similarity_thresh,
    dataset_path,
    detector,
    rtmpose_model,
    use_rtm_kpss,
    use_kpr=False,
):
    """Add ranking charts and candidate grids for all databases"""

    # Convert dict to sorted list if needed
    appearance_sorted = _convert_db_to_sorted_list(appearance_sorted)
    face_sorted = _convert_db_to_sorted_list(face_sorted)
    faceid_sorted = _convert_db_to_sorted_list(faceid_sorted)

    # 1. Appearance Ranking Chart (Row 0, cols 1-7)
    ax = fig.add_subplot(gs[0, 1:])
    _draw_ranking_chart(
        ax,
        appearance_sorted,
        target_person_name,
        similarity_thresh,
        "Appearance Database - Top 8 Candidates",
        max_candidates=8,
    )

    # 2. Top 8 Appearance Candidates (Rows 1-2, cols 0-3)
    appearance_positions = [
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
    ]
    for idx, (person_name, (similarity, matched_path)) in enumerate(
        appearance_sorted[:8]
    ):
        row, col = appearance_positions[idx]
        ax = fig.add_subplot(gs[row, col])

        ref_img = _load_matched_image(matched_path, person_name, dataset_path)
        if ref_img is None:
            _add_placeholder(
                ax, idx, person_name, similarity, "(No image)", "lightcoral"
            )
            continue

        _display_candidate(
            ax,
            ref_img,
            person_name,
            similarity,
            idx,
            target_person_name,
            detector,
            similarity_thresh,
            rtmpose_model,
            use_rtm_kpss,
            use_kpr,
            draw_keypoints=True,  # Draw keypoints for appearance matching results
        )

    # 3. Face Database Results (if available)
    if len(face_sorted) > 0:
        # Face ranking chart (Row 1, cols 4-7)
        ax = fig.add_subplot(gs[1, 4:])
        _draw_ranking_chart(
            ax,
            face_sorted,
            target_person_name,
            similarity_thresh,
            "Face Database - Top 4 Candidates",
            max_candidates=4,
        )

        # Top 4 Face Candidates (Row 2, cols 4-7)
        face_positions = [(2, 4), (2, 5), (2, 6), (2, 7)]
        for idx, (person_name, (similarity, matched_path)) in enumerate(
            face_sorted[:4]
        ):
            row, col = face_positions[idx]
            ax = fig.add_subplot(gs[row, col])

            ref_img = _load_matched_image(matched_path, person_name, dataset_path)
            if ref_img is None:
                _add_placeholder(
                    ax, idx, person_name, similarity, "(No image)", "skyblue"
                )
                continue

            _display_candidate(
                ax,
                ref_img,
                person_name,
                similarity,
                idx,
                target_person_name,
                detector,
                similarity_thresh,
                rtmpose_model,
                use_rtm_kpss,
                use_kpr,
                draw_keypoints=False,  # Don't draw keypoints for face matching results
                bbox_color="magenta",  # Use distinct color for face matching candidates
            )

    # 4. Face Recognition Results (if available)
    if len(faceid_sorted) > 0:
        # Show as text box with identity labels (Row 3, cols 0-7)
        ax = fig.add_subplot(gs[3, :])
        ax.axis("off")

        top_faceid = faceid_sorted[: min(10, len(faceid_sorted))]
        result_text = "Face Recognition Results (Labeled Identities):\n\n"

        # Data format: [(identity, (similarity, path))]
        for idx, (identity, (similarity, _)) in enumerate(top_faceid, 1):
            status = "✓" if similarity > similarity_thresh else "✗"
            color_code = (
                "TARGET"
                if identity == target_person_name
                else "MATCH"
                if similarity > similarity_thresh
                else "OTHER"
            )
            result_text += (
                f"{idx:2d}. {identity:20s} {similarity:.4f} {status} [{color_code}]\n"
            )

        ax.text(
            0.5,
            0.5,
            result_text,
            transform=ax.transAxes,
            fontsize=10,
            family="monospace",
            verticalalignment="center",
            horizontalalignment="center",
            bbox=dict(boxstyle="round,pad=1", facecolor="lightyellow", alpha=0.8),
        )
        ax.set_title(
            "Face Recognition Database Results", fontweight="bold", fontsize=12, pad=10
        )


def _display_candidate(
    ax,
    ref_img,
    person_name,
    similarity,
    idx,
    target_person_name,
    detector,
    similarity_thresh,
    rtmpose_model=None,
    use_rtm_kpss=False,
    use_kpr=False,
    draw_keypoints=True,
    bbox_color="cyan",
):
    """Display candidate image with bbox and optional appearance keypoints"""
    ref_img_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    ax.imshow(ref_img_rgb)

    # Draw face bbox if detected
    try:
        bboxes, _ = detector.detect(ref_img)
        if len(bboxes) > 0:
            _draw_bbox(ax, bboxes[0], color=bbox_color, linewidth=3)
    except Exception as e:
        logger.debug(f"Could not detect face: {e}")

    # Draw appearance keypoints (17-point for KPR or 5-point for ArcFace)
    if draw_keypoints:
        try:
            if use_kpr and rtmpose_model is not None:
                # For KPR: extract all 17 COCO keypoints with confidence
                pose_kps = rtmpose_model.detect_all_keypoints(ref_img)
                if pose_kps is None:
                    pose_kps = np.zeros((17, 3), dtype=np.float32)
            else:
                # For ArcFace: extract 5 selected keypoints (RTMPose or dummy)
                pose_kps = get_pose_keypoints(ref_img, rtmpose_model, use_rtm_kpss)
            _draw_keypoints(ax, pose_kps)
        except Exception as e:
            logger.debug(f"Could not extract appearance keypoints: {e}")

    # Color code by match quality
    if person_name == target_person_name:
        color, prefix = "green", f"#{idx + 1} TARGET"
    elif similarity > similarity_thresh:
        color, prefix = "orange", f"#{idx + 1} MATCH"
    else:
        color, prefix = "red", f"#{idx + 1} OTHER"

    ax.set_title(
        f"{prefix}\n{person_name}: {similarity:.3f}",
        fontsize=9,
        color=color,
        fontweight="bold",
    )
    ax.axis("off")
