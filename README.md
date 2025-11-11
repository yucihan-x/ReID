# Person Re-Identification System

A comprehensive person re-identification system with three independent and decoupled matching modes.

---

## Pipeline Overview

```
Query Image
     ↓
[1] Face Detection (SCRFD)
     ↓
[2] Mode Selection Logic
     ├─ Face Detected → Follow user arguments
     └─ No Face → Force appearance matching
     ↓
[3] Database Building
     ├─ Appearance Database (optional)
     ├─ Face ReID Database (optional)
     └─ Face Recognition Database (optional)
     ↓
[4] Feature Extraction
     ├─ Query Features
     └─ Gallery Features
     ↓
[5] Similarity Search (FAISS)
     ↓
[6] Ranking & Visualization
```

---

## Three Independent ReID Modes

The system supports three **independent and decoupled** re-identification modes:

### 1️⃣ **Appearance ReID** (`--appearance-reid`)
- **Purpose**: Match people by body/clothing appearance
- **Features**: ArcFace embeddings with body keypoints OR KPR with 17 COCO keypoints
- **Database**: `appearance_database` (built from gallery images)
- **Gallery**: All images from dataset (**excludes query image**)
- **Use Case**: Full-body person matching, works even without visible faces

### 2️⃣ **Face ReID** (`--face-reid`)
- **Purpose**: Match people using facial features
- **Features**: ArcFace embeddings with SCRFD face keypoints (5 facial landmarks)
- **Database**: `face_database` (built from gallery images with faces)
- **Gallery**: All images from dataset (extracts face keypoints if face detected)
- **Use Case**: High-accuracy matching when faces are clearly visible

### 3️⃣ **Face Recognition** (`--use-face-recognition`)
- **Purpose**: Match against pre-registered identities with labels
- **Features**: Pre-extracted face embeddings from pickle file
- **Database**: `face_recognition_database` (loaded from pre-built features)
- **Gallery**: Pre-registered labeled identities (not from gallery images)
- **Use Case**: Identity verification against known database

---

## Query Face Detection Logic

**CRITICAL**: The system **always** performs face detection on the query image first. The result determines which modes are enabled:

```
┌─────────────────────────────────────────────────────────────┐
│  STEP 1: Detect Face in Query Image                        │
└─────────────────────────────────────────────────────────────┘
                            ↓
              ┌─────────────┴─────────────┐
              ↓                           ↓
   ✅ FACE DETECTED              ❌ NO FACE DETECTED
              ↓                           ↓
   ┌──────────────────────┐    ┌──────────────────────┐
   │ Follow User Arguments│    │  Override Arguments  │
   ├──────────────────────┤    ├──────────────────────┤
   │ ✓ Appearance ReID:   │    │ ✓ Appearance ReID:   │
   │   args.appearance_reid│   │   FORCE TRUE         │
   │                      │    │   (fallback)         │
   │ ✓ Face ReID:         │    │                      │
   │   args.face_reid     │    │ ✗ Face ReID:         │
   │                      │    │   FORCE FALSE        │
   │ ✓ Face Recognition:  │    │   (no face to match) │
   │   args.use_face_rec  │    │                      │
   │                      │    │ ✗ Face Recognition:  │
   │                      │    │   FORCE FALSE        │
   │                      │    │   (no face to match) │
   └──────────────────────┘    └──────────────────────┘
              ↓                           ↓
   ┌──────────────────────────────────────────────┐
   │  STEP 2: Build Databases & Run Matching     │
   │  • Only enabled databases are built          │
   │  • Query image excluded from all databases   │
   │  • Best match across all databases wins      │
   └──────────────────────────────────────────────┘
```

**Key Rules:**
1. ✅ **Face Detected**: All modes follow user arguments
2. ❌ **No Face Detected**:
   - Appearance ReID → **Force ON** (body matching as fallback)
   - Face ReID → **Force OFF** (cannot match face without face)
   - Face Recognition → **Force OFF** (cannot match face without face)

---

## How It Works

### Stage 1: Query Analysis
1. Load query image
2. Run SCRFD face detector
3. Apply mode selection logic based on face detection result

### Stage 2: Database Building
- **Appearance Database**: Extract features from all gallery images (excluding query)
  - Use RTMPose for body keypoints OR dummy grid keypoints
  - Use ArcFace OR KPR for feature extraction
- **Face Database**: Extract face features from gallery images with detected faces
  - Use SCRFD for face keypoints (5 facial landmarks)
  - Use ArcFace for face embeddings
- **Face Recognition Database**: Load pre-extracted features from pickle file

### Stage 3: Feature Extraction
- **Query Features**: Extract features from query image using enabled modes
- **Gallery Features**: Already extracted during database building

### Stage 4: Similarity Search
- Use FAISS for efficient similarity search (L2 distance)
- Search each enabled database independently
- Rank candidates by similarity score

### Stage 5: Result Fusion
- Best match across all enabled databases wins
- Return top candidates with similarity scores
- Generate visualization dashboard

---

## Technical Components

### Models
- **SCRFD**: Face detection (Sample and Computation Redistribution for Efficient Face Detection)
- **ArcFace**: Face/appearance feature extraction (512-d embeddings)
- **KPR**: Keypoint Promptable Re-identification (part-based embeddings, optional)
- **RTMPose**: Pose estimation (17 COCO keypoints, optional)

### Database
- **Backend**: FAISS (Facebook AI Similarity Search)
- **Metric**: L2 distance / Cosine similarity
- **Storage**: Persistent on-disk storage with metadata

### Model Profiles

Three weight profiles available (via `--arcface-model`):

| Profile | Detection | Recognition | Description |
|---------|-----------|-------------|-------------|
| **s** (small) | det_500m.onnx | w600k_mbf.onnx | Fast inference, lower accuracy |
| **m** (medium) | det_2.5g.onnx | w600k_mbf.onnx | Balanced (recommended) |
| **l** (large) | det_10g.onnx | w600k_r50.onnx | Highest accuracy, slower |

---

## Setup

### Weight Files

Download the pre-trained model weights from [Google Drive](https://drive.google.com/file/d/1c8BlNwtzs66Py_rSIxogWmVlrX448K1i/view?usp=sharing).

Place model weight files in the following directories:

- **ReID weights**: `reid/weights/`
- **KPR weights**: `kpr/pretrained_models/`

---

## Command-Line Arguments

```bash
# Core arguments
python main.py \
  --dataset <path>              # Gallery dataset path
  --source <path>               # Query image (optional, random if not set)

# Matching modes (independent)
  --appearance-reid             # Enable appearance matching (default: True)
  --no-appearance-reid          # Disable appearance matching
  --face-reid                   # Enable face ReID (default: True)
  --use-face-recognition        # Enable face recognition (default: True)

# Appearance feature extraction
  --use-kpr                     # Use KPR for appearance (default: True)
  --no-use-kpr                  # Use ArcFace for appearance
  --use-rtm-kpss                # Use RTMPose keypoints (default: False)

# Model selection
  --arcface-model {s,m,l}       # Model size (default: s)

# Performance
  --use-gpu                     # Enable GPU (default: True)
  --batch-size <int>            # Batch size (default: 1024)

# Thresholds
  --similarity-thresh <float>   # Similarity threshold (default: 1.0)
  --confidence-thresh <float>   # Face detection confidence (default: 0.5)
  --max-candidates <int>        # Max gallery candidates (default: 60)
```

---

## Directory Structure

```
reidv1/
├── main.py                                    # Entry point
├── utils.py                                   # Helper functions & visualization
├── build_face_features.py                     # Pre-extract face features
├── reid/                                      # Core modules
│   ├── models/                                # SCRFD, ArcFace, RTMPose
│   └── database/                              # FAISS database management
├── kpr/                                       # KPR implementation
│   └── torchreid/                             # KPR framework
├── database/                                  # Stored databases
│   ├── reid_database_appearance/              # Appearance features
│   ├── reid_database_face/                    # Face features
│   └── reid_database_faceid/                  # Face recognition features
└── results/                                   # Output visualizations
```

---

## Output

The system generates:
1. **Console output**: Ranked list of matches with similarity scores
2. **Visualization dashboard**: `face_reid_analysis_scrfd_arcface.png`
   - Query image with detected face bbox and keypoints
   - Top 8 appearance matching candidates
   - Top 4 face ReID candidates (if enabled)
   - Face recognition results (if enabled)
   - Ranking charts for each database
