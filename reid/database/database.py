import os
import faiss
import numpy as np
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, List


class Database:
    def __init__(
        self,
        embedding_size: int = 512,
        db_path: str = "./database/reid_database",
        max_workers: int = 4
    ) -> None:
        """
        Initialize the FAISS database with CPU index and thread support.

        Args:
            embedding_size: Dimension of embeddings (default: 512)
            db_path: Database storage directory
            max_workers: Number of worker threads
        """
        self.embedding_size = embedding_size
        self.db_path = db_path
        self.index_file = os.path.join(db_path, "faiss_index.bin")
        self.meta_file = os.path.join(db_path, "metadata.json")
        self.max_workers = max_workers
        self._shutdown = False

        os.makedirs(db_path, exist_ok=True)

        # Create CPU index (GPU only used for feature extraction, not FAISS)
        self.index = faiss.IndexFlatIP(embedding_size)
        logging.info("Using CPU FAISS index")

        # Thread pool for parallel processing
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

        # Thread-safe lock for concurrent operations
        self.lock = threading.RLock()

        # Stores associated data for each embedding: {"name": str, "path": str}
        self.metadata = []

    def add_face(self, embedding: np.ndarray, name: str, image_path: str = "") -> None:
        """Add a single embedding to the database."""
        normalized_embedding = embedding / np.linalg.norm(embedding)
        with self.lock:
            self.index.add(np.array([normalized_embedding], dtype=np.float32))
            self.metadata.append({"name": name, "path": image_path})

    def search(self, embedding: np.ndarray, threshold: float = 0.4) -> Tuple[str, float, str]:
        """Search for the closest match in the database.

        Returns:
            (name, similarity, image_path)
        """
        return self._search_internal(embedding, threshold)

    def _search_internal(self, embedding: np.ndarray, threshold: float = 0.4) -> Tuple[str, float, str]:
        """Internal search method (thread-safe)."""
        if self.index.ntotal == 0:
            return "Unknown", 0.0, ""

        normalized_embedding = embedding / np.linalg.norm(embedding)
        with self.lock:
            similarities, indices = self.index.search(np.array([normalized_embedding], dtype=np.float32), 1)

        similarity = float(similarities[0][0])
        idx = indices[0][0]

        if similarity > threshold and idx < len(self.metadata):
            meta = self.metadata[idx]
            return meta["name"], similarity, meta["path"]

        # Return matched metadata even if below threshold (for debugging/visualization)
        if idx < len(self.metadata):
            meta = self.metadata[idx]
            return meta["name"], similarity, meta["path"]

        return "Unknown", similarity, ""

    def batch_search(self, embeddings: List[np.ndarray], threshold: float = 0.4) -> List[Tuple[str, float]]:
        """Batch search with automatic sequential/parallel selection."""
        if not embeddings:
            return []

        # Use sequential processing for small batches to avoid threading overhead
        if len(embeddings) < 10:
            with self.lock:
                results = []
                for embedding in embeddings:
                    result = self._search_internal(embedding, threshold)
                    results.append(result)
                return results
        else:
            return self.batch_search_parallel(embeddings, threshold)

    def batch_search_parallel(self, embeddings: List[np.ndarray], threshold: float = 0.4) -> List[Tuple[str, float]]:
        """Parallel batch search (maintains input order)."""
        if self._shutdown:
            # Fallback to sequential processing if executor is shutdown
            return self.batch_search(embeddings, threshold)

        # Submit all searches to thread pool with indices to maintain order
        futures = []
        for i, emb in enumerate(embeddings):
            future = self.executor.submit(self._search_internal, emb, threshold)
            futures.append((i, future))

        # Gather results in the correct order
        results = [None] * len(embeddings)
        for i, future in futures:
            try:
                results[i] = future.result()
            except Exception as e:
                logging.error(f"Error in batch search for embedding {i}: {e}")
                results[i] = ("Unknown", 0.0)

        return results

    def add_faces_batch(self, embeddings: List[np.ndarray], names: List[str], image_paths: List[str] = None) -> None:
        """Add multiple embeddings to the database in batch."""
        normalized_embeddings = [emb / np.linalg.norm(emb) for emb in embeddings]

        # If no paths provided, use empty strings
        if image_paths is None:
            image_paths = [""] * len(names)

        with self.lock:
            self.index.add(np.array(normalized_embeddings, dtype=np.float32))
            for name, path in zip(names, image_paths):
                self.metadata.append({"name": name, "path": path})

    def save(self) -> None:
        """Save FAISS index and metadata to disk."""
        with self.lock:
            try:
                # Save CPU index
                faiss.write_index(self.index, self.index_file)

                with open(self.meta_file, 'w', encoding='utf-8') as f:
                    json.dump(self.metadata, f, ensure_ascii=False, indent=2)
                logging.info(f"Face database saved with {self.index.ntotal} faces")
            except Exception as e:
                logging.error(f"Failed to save face database: {e}")
                raise

    def load(self) -> bool:
        """Load FAISS index and metadata from disk. Returns True if successful."""
        if os.path.exists(self.index_file) and os.path.exists(self.meta_file):
            with self.lock:
                try:
                    # Load CPU index from disk
                    self.index = faiss.read_index(self.index_file)

                    with open(self.meta_file, 'r', encoding='utf-8') as f:
                        self.metadata = json.load(f)
                    logging.info(f"Loaded face database with {self.index.ntotal} faces")
                    return True
                except Exception as e:
                    logging.error(f"Failed to load face database: {e}")
                    return False
        return False

    def _cleanup(self):
        """Clean up resources."""
        if not self._shutdown:
            self._shutdown = True
            if hasattr(self, 'executor'):
                self.executor.shutdown(wait=True)

    def close(self):
        """Close the database and clean up resources."""
        self._cleanup()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self._cleanup()

    def __del__(self):
        """Cleanup on deletion."""
        try:
            self._cleanup()
        except:
            pass
