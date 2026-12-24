"""오프라인 로컬 지식베이스 — 폴더의 문서를 증분 학습."""
import argparse
import hashlib
import json
import os
import time

from .knowledge import KnowledgeStore
from .morphology import MorphologyLearner
from .syntax import SyntaxLearner
from .extractor import FactExtractor
from .parser import extract_sentences, tokenize_stream

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".json"})


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text_for_learning(path):
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    if ext == ".json":
        try:
            data = json.loads(raw)
            return json.dumps(data, ensure_ascii=False, indent=0)
        except (json.JSONDecodeError, ValueError):
            return raw
    return raw


class LocalKnowledgeBase:
    """로컬 폴더의 문서를 해시 기반으로 증분 학습."""

    def __init__(self, manifest_path=None, knowledge_db="knowledge.db"):
        self.manifest_path = manifest_path
        self.manifest = {}
        self.knowledge_db = knowledge_db
        if manifest_path:
            self.load_manifest()

    def load_manifest(self):
        if not self.manifest_path or not os.path.exists(self.manifest_path):
            self.manifest = {}
            return False
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.manifest = data if isinstance(data, dict) else {}
            return True
        except (OSError, json.JSONDecodeError, ValueError):
            self.manifest = {}
            return False

    def save_manifest(self):
        if not self.manifest_path:
            return
        tmp_path = f"{self.manifest_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.manifest_path)

    def _iter_files(self, folder, recursive=True):
        if recursive:
            for root, dirs, files in os.walk(folder):
                dirs.sort()
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in SUPPORTED_EXTENSIONS:
                        yield os.path.join(root, fn)
        else:
            for fn in sorted(os.listdir(folder)):
                full = os.path.join(folder, fn)
                if os.path.isfile(full) and os.path.splitext(fn)[1].lower() in SUPPORTED_EXTENSIONS:
                    yield full

    def scan_and_ingest(self, folder, max_files=50, recursive=True, force=False):
        if not folder or not os.path.isdir(folder):
            return {
                "ok": False,
                "error": f"폴더를 찾을 수 없습니다: {folder}",
                "scanned": 0, "ingested": 0, "skipped": 0, "failed": 0,
                "tokens_learned": 0, "facts_extracted": 0,
            }

        knowledge = KnowledgeStore(self.knowledge_db)
        morphology = MorphologyLearner()
        syntax = SyntaxLearner(morphology)
        extractor = FactExtractor(morphology, syntax)

        scanned = 0
        ingested = 0
        skipped = 0
        failed = 0
        tokens_learned = 0
        facts_extracted = 0
        ingested_files = []
        all_sentences = []

        for path in self._iter_files(folder, recursive=recursive):
            if ingested >= max(1, int(max_files)):
                break
            scanned += 1
            abs_path = os.path.abspath(path)
            try:
                digest = _file_sha256(abs_path)
            except OSError:
                failed += 1
                continue

            prev = self.manifest.get(abs_path)
            if not force and isinstance(prev, dict) and prev.get("sha256") == digest:
                skipped += 1
                continue

            try:
                text = _read_text_for_learning(abs_path)
            except OSError:
                failed += 1
                continue

            toks = tokenize_stream(text)
            if len(toks) < 2:
                skipped += 1
                continue

            sents = extract_sentences(text, max_sentences=50)
            all_sentences.extend(sents)

            self.manifest[abs_path] = {
                "sha256": digest,
                "tokens": len(toks),
                "updated_at": int(time.time()),
                "name": os.path.basename(abs_path),
            }
            ingested += 1
            tokens_learned += len(toks)
            ingested_files.append(os.path.basename(abs_path))

        if all_sentences:
            morphology.observe(all_sentences)
            morphology.learn()
            syntax.observe(all_sentences)
            syntax.learn()

        for sent in all_sentences:
            for subject, predicate, obj, conf in extractor.extract(sent):
                knowledge.add_fact(
                    subject, predicate, obj,
                    source="local_kb", confidence=conf,
                )
                facts_extracted += 1

        knowledge.close()

        if self.manifest_path:
            self.save_manifest()

        return {
            "ok": True,
            "folder": os.path.abspath(folder),
            "scanned": scanned,
            "ingested": ingested,
            "skipped": skipped,
            "failed": failed,
            "tokens_learned": tokens_learned,
            "facts_extracted": facts_extracted,
            "files": ingested_files,
        }


def main():
    p = argparse.ArgumentParser(description="오프라인 로컬 지식베이스 폴더 증분 학습 CLI")
    p.add_argument("--dir", required=True, help="학습할 문서 폴더 경로")
    p.add_argument("--knowledge-db", default="knowledge.db", help="지식 저장소 DB")
    p.add_argument("--manifest", default="local_kb_manifest.json",
                   help="증분 학습 해시 매니페스트 JSON 경로")
    p.add_argument("--max-files", type=int, default=50)
    p.add_argument("--force", action="store_true", help="해시 동일 파일도 재학습")
    p.add_argument("--no-recursive", action="store_true")
    args = p.parse_args()

    kb = LocalKnowledgeBase(
        manifest_path=args.manifest,
        knowledge_db=args.knowledge_db,
    )
    result = kb.scan_and_ingest(
        args.dir,
        max_files=args.max_files,
        recursive=not args.no_recursive,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()