import cv2
import numpy as np
from logging import getLogger
from onnxruntime import InferenceSession
from typing import List

from ..utils.helpers import face_alignment
from ..utils.gpu_utils import create_optimized_session

__all__ = ["ArcFace"]

logger = getLogger(__name__)


class ArcFace:
    """
    ArcFace Model for Face Recognition

    This class implements a face encoder using the ArcFace architecture,
    loading a pre-trained model from an ONNX file with GPU acceleration and batch processing.
    """

    def __init__(self, model_path: str, use_gpu: bool = True) -> None:
        """
        Initializes the ArcFace face encoder model.

        Args:
            model_path (str): Path to ONNX model file.
            use_gpu (bool): Whether to use GPU acceleration. Defaults to True.

        Raises:
            RuntimeError: If model initialization fails.
        """
        self.model_path = model_path
        self.input_size = (112, 112)
        self.normalization_mean = 127.5
        self.normalization_scale = 127.5
        self.use_gpu = use_gpu

        logger.info(f"Initializing ArcFace model from {self.model_path}")

        try:
            self.session = create_optimized_session(
                self.model_path,
                use_cuda=use_gpu,
                device_id=0
            )

            input_config = self.session.get_inputs()[0]
            self.input_name = input_config.name

            input_shape = input_config.shape
            model_input_size = tuple(input_shape[2:4][::-1])
            if model_input_size != self.input_size:
                logger.warning(
                    f"Model input size {model_input_size} differs from configured size {self.input_size}"
                )

            self.output_names = [o.name for o in self.session.get_outputs()]
            self.output_shape = self.session.get_outputs()[0].shape
            self.embedding_size = self.output_shape[1]

            assert len(self.output_names) == 1, "Expected only one output node."

            providers = self.session.get_providers()
            if 'CUDAExecutionProvider' in providers:
                logger.info(f"ArcFace initialized with GPU acceleration (embedding size: {self.embedding_size})")
            else:
                logger.info(f"ArcFace initialized with CPU (embedding size: {self.embedding_size})")

        except Exception as e:
            logger.error(f"Failed to load face encoder model from '{self.model_path}'", exc_info=True)
            raise RuntimeError(f"Failed to initialize model session for '{self.model_path}'") from e

    def preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """
        Preprocess the face image: resize, normalize, and convert to the required format.

        Args:
            face_image (np.ndarray): Input face image in BGR format.

        Returns:
            np.ndarray: Preprocessed image blob ready for inference.
        """
        resized_face = cv2.resize(face_image, self.input_size)

        if isinstance(self.normalization_scale, (list, tuple)):
            # Handle per-channel normalization
            rgb_face = cv2.cvtColor(resized_face, cv2.COLOR_BGR2RGB).astype(np.float32)

            mean_array = np.array(self.normalization_mean, dtype=np.float32)
            scale_array = np.array(self.normalization_scale, dtype=np.float32)
            normalized_face = (rgb_face - mean_array) / scale_array

            # Change to NCHW format (batch, channels, height, width)
            transposed_face = np.transpose(normalized_face, (2, 0, 1))
            face_blob = np.expand_dims(transposed_face, axis=0)
        else:
            # Single-value normalization using cv2.dnn
            face_blob = cv2.dnn.blobFromImage(
                resized_face,
                scalefactor=1.0 / self.normalization_scale,
                size=self.input_size,
                mean=(self.normalization_mean,)*3,
                swapRB=True
            )
        return face_blob

    def get_embedding(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        normalized: bool = False
    ) -> np.ndarray:
        """
        Extract face embedding from an image using facial landmarks for alignment.

        Args:
            image (np.ndarray): Input image in BGR format.
            landmarks (np.ndarray): 5-point facial landmarks for alignment.
            normalized (bool): Normalize output vector embedding. Defaults to False.

        Returns:
            np.ndarray: Face embedding vector.

        Raises:
            ValueError: If inputs are invalid.
        """
        if image is None or landmarks is None:
            raise ValueError("Image and landmarks must not be None")

        try:
            aligned_face, _ = face_alignment(image, landmarks)
            face_blob = self.preprocess(aligned_face)
            embedding = self.session.run(self.output_names, {self.input_name: face_blob})[0]

            if normalized:
                # L2 normalization of embedding
                norm = np.linalg.norm(embedding, axis=1, keepdims=True)
                normalized_embedding = embedding / norm
                return normalized_embedding.flatten()

            return embedding.flatten()

        except Exception as e:
            logger.error(f"Error extracting face embedding: {e}")
            raise

    def get_embeddings_batch(
        self,
        images: List[np.ndarray],
        landmarks_list: List[np.ndarray],
        normalized: bool = False,
        batch_size: int = 32
    ) -> List[np.ndarray]:
        """
        Extract face embeddings from multiple images in batches for GPU efficiency.

        Args:
            images (List[np.ndarray]): List of input images in BGR format.
            landmarks_list (List[np.ndarray]): List of 5-point facial landmarks.
            normalized (bool): Normalize output vector embeddings. Defaults to False.
            batch_size (int): Batch size for GPU processing. Defaults to 32.

        Returns:
            List[np.ndarray]: List of face embedding vectors.

        Raises:
            ValueError: If inputs are invalid.
        """
        if not images or not landmarks_list:
            raise ValueError("Images and landmarks must not be empty")

        if len(images) != len(landmarks_list):
            raise ValueError("Number of images and landmarks must match")

        embeddings = []

        try:
            # Process in batches for optimal GPU utilization
            for batch_start in range(0, len(images), batch_size):
                batch_end = min(batch_start + batch_size, len(images))
                batch_images = images[batch_start:batch_end]
                batch_landmarks = landmarks_list[batch_start:batch_end]

                # Align and preprocess all faces in batch
                batch_blobs = []
                for img, lmks in zip(batch_images, batch_landmarks):
                    if img is None or lmks is None:
                        # Skip invalid entries
                        continue
                    aligned_face, _ = face_alignment(img, lmks)
                    face_blob = self.preprocess(aligned_face)
                    batch_blobs.append(face_blob)

                if not batch_blobs:
                    continue

                # Stack into single batch tensor
                batch_input = np.vstack(batch_blobs)

                # Run batch inference on GPU
                batch_embeddings = self.session.run(self.output_names, {self.input_name: batch_input})[0]

                # Process results
                for embedding in batch_embeddings:
                    if normalized:
                        norm = np.linalg.norm(embedding)
                        embeddings.append(embedding / norm)
                    else:
                        embeddings.append(embedding)

            return embeddings

        except Exception as e:
            logger.error(f"Error extracting batch embeddings: {e}")
            raise
