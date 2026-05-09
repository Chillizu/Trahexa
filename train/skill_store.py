"""ChromaDB vector store for reusable bash skills.

Each skill stores:
- Description (text of what the skill does)
- Commands (bash commands to execute)
- Embedding (vector for similarity search)
- Stats: use_count, success_count, total_attempts, last_used
"""

from __future__ import annotations

import json
import time
import os
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer


DEFAULT_COLLECTION = "bash_skills"
MAX_SKILLS = 10000
EMBED_MODEL = "all-MiniLM-L6-v2"  # lightweight, ~80MB


class Skill:
    """A single reusable bash skill."""

    def __init__(
        self,
        skill_id: str,
        description: str,
        commands: list[str],
        use_count: int = 0,
        success_count: int = 0,
        total_attempts: int = 0,
        last_used: float = 0.0,
    ):
        self.skill_id = skill_id
        self.description = description
        self.commands = commands
        self.use_count = use_count
        self.success_count = success_count
        self.total_attempts = total_attempts
        self.last_used = last_used

    @property
    def success_rate(self) -> float:
        if self.total_attempts == 0:
            return 0.0
        return self.success_count / self.total_attempts

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "description": self.description,
            "commands": self.commands,
            "use_count": self.use_count,
            "success_count": self.success_count,
            "total_attempts": self.total_attempts,
            "last_used": self.last_used,
            "success_rate": self.success_rate,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Skill":
        return cls(**{k: v for k, v in d.items() if k in cls.__init__.__code__.co_varnames})


class SkillStore:
    """ChromaDB-backed vector store for skills."""

    def __init__(
        self,
        persist_directory: str = "data/skills",
        collection_name: str = DEFAULT_COLLECTION,
        max_skills: int = MAX_SKILLS,
        similarity_threshold: float = 0.95,
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.max_skills = max_skills
        self.similarity_threshold = similarity_threshold
        self._embedder: SentenceTransformer | None = None
        self._db: chromadb.Collection | None = None
        self._init_chromadb()

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def _init_chromadb(self) -> None:
        """Initialize ChromaDB client and collection."""
        os.makedirs(self.persist_directory, exist_ok=True)
        client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # Delete existing collection if it exists to avoid dimension mismatch
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._db = client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, text: str) -> list[float]:
        """Get embedding vector for text."""
        return self.embedder.encode(text).tolist()

    def _compute_id(self, description: str) -> str:
        """Deterministic skill ID from description."""
        import hashlib
        return hashlib.md5(description.encode()).hexdigest()[:16]

    # ── Public API ───────────────────────────────────────────────

    def add_skill(
        self,
        description: str,
        commands: list[str],
    ) -> Skill | None:
        """Add a skill with deduplication. Returns None if duplicate."""
        skill_id = self._compute_id(description)
        embedding = self._embed(description)

        # Check for duplicates via cosine similarity
        if self._db.count() > 0:
            results = self._db.query(
                query_embeddings=[embedding],
                n_results=1,
                include=["distances"],
            )
            if results["distances"] and results["distances"][0]:
                min_dist = results["distances"][0][0]
                # Cosine distance < threshold → similar enough to be duplicate
                if (1 - min_dist) >= self.similarity_threshold:
                    # Increment use_count on existing skill
                    existing_id = results["ids"][0][0]
                    try:
                        existing = self._db.get(existing_id)
                        meta = existing["metadatas"][0] if existing["metadatas"] else {}
                        meta["use_count"] = meta.get("use_count", 0) + 1
                        self._db.update(ids=[existing_id], metadatas=[meta])
                    except Exception:
                        pass
                    return None

        # Capacity management: evict LRU if at limit
        if self._db.count() >= self.max_skills:
            self._evict_lru()

        skill = Skill(skill_id=skill_id, description=description, commands=commands)
        self._db.add(
            ids=[skill_id],
            embeddings=[embedding],
            documents=[description],
            metadatas=[{
                "commands": json.dumps(commands),
                "use_count": 0,
                "success_count": 0,
                "total_attempts": 0,
                "last_used": time.time(),
            }],
        )
        return skill

    def retrieve(self, description: str, n: int = 3) -> list[Skill]:
        """Retrieve top-n most similar skills."""
        if self._db.count() == 0:
            return []

        embedding = self._embed(description)
        results = self._db.query(
            query_embeddings=[embedding],
            n_results=min(n, self._db.count()),
            include=["documents", "metadatas", "distances"],
        )

        skills = []
        for i in range(len(results["ids"][0])):
            skill_id = results["ids"][0][i]
            doc = results["documents"][0][i] if results["documents"] else ""
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 0.0

            commands = json.loads(meta.get("commands", "[]"))
            skill = Skill(
                skill_id=skill_id,
                description=doc,
                commands=commands,
                use_count=meta.get("use_count", 0),
                success_count=meta.get("success_count", 0),
                total_attempts=meta.get("total_attempts", 0),
                last_used=meta.get("last_used", 0.0),
            )
            skills.append(skill)

            # Update use_count
            meta["use_count"] = meta.get("use_count", 0) + 1
            meta["last_used"] = time.time()
            try:
                self._db.update(ids=[skill_id], metadatas=[meta])
            except Exception:
                pass

        return skills

    def update_stats(self, skill_id: str, success: bool) -> None:
        """Update success/total counts for a skill."""
        try:
            existing = self._db.get(skill_id)
            if not existing or not existing["metadatas"]:
                return
            meta = dict(existing["metadatas"][0])
            meta["total_attempts"] = meta.get("total_attempts", 0) + 1
            if success:
                meta["success_count"] = meta.get("success_count", 0) + 1
            self._db.update(ids=[skill_id], metadatas=[meta])
        except Exception:
            pass

    def get_skill(self, skill_id: str) -> Skill | None:
        """Get a specific skill by ID."""
        try:
            result = self._db.get(skill_id)
            if not result or not result["documents"]:
                return None
            meta = result["metadatas"][0] if result["metadatas"] else {}
            return Skill(
                skill_id=skill_id,
                description=result["documents"][0],
                commands=json.loads(meta.get("commands", "[]")),
                use_count=meta.get("use_count", 0),
                success_count=meta.get("success_count", 0),
                total_attempts=meta.get("total_attempts", 0),
                last_used=meta.get("last_used", 0.0),
            )
        except Exception:
            return None

    def export_top(self, n: int = 20, output_path: str | None = None) -> list[Skill]:
        """Export top-n most-used skills. Optionally write to JSONL."""
        if self._db.count() == 0:
            return []

        all_data = self._db.get(include=["documents", "metadatas"])
        skills = []
        for i in range(len(all_data["ids"])):
            meta = all_data["metadatas"][i] if all_data["metadatas"] else {}
            skills.append(Skill(
                skill_id=all_data["ids"][i],
                description=all_data["documents"][i],
                commands=json.loads(meta.get("commands", "[]")),
                use_count=meta.get("use_count", 0),
                success_count=meta.get("success_count", 0),
                total_attempts=meta.get("total_attempts", 0),
                last_used=meta.get("last_used", 0.0),
            ))

        skills.sort(key=lambda s: s.use_count, reverse=True)
        top = skills[:n]

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w") as f:
                for s in top:
                    f.write(json.dumps(s.to_dict()) + "\n")

        return top

    def count(self) -> int:
        return self._db.count()

    def _evict_lru(self) -> None:
        """Evict the least-recently-used skill."""
        all_data = self._db.get(include=["metadatas"])
        if not all_data["ids"]:
            return

        # Find skill with lowest use_count
        min_use = float("inf")
        target_id = all_data["ids"][0]
        for i, sid in enumerate(all_data["ids"]):
            meta = all_data["metadatas"][i] if all_data["metadatas"] else {}
            uc = meta.get("use_count", 0)
            if uc < min_use:
                min_use = uc
                target_id = sid

        try:
            self._db.delete(ids=[target_id])
        except Exception:
            pass

    def clear(self) -> None:
        """Wipe all skills (for testing)."""
        self._init_chromadb()
