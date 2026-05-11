# Show sample chunks from the built store
import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
from scripts.rag_store import RAGStore
from scripts.common import LESSON_DIR

store = RAGStore.load(str(LESSON_DIR / "rag_store"))
print(f"Loaded {len(store._chunks)} chunks from {len(set(c['doc'] for c in store._chunks))} docs")
print()
print("=== Sample chunk (a table row the model kept getting wrong) ===")
# Find the chunk containing 26,404
for c in store._chunks:
    if "26,404" in c["text"]:
        print(f"doc={c['doc']}  page={c['page']}  id={c['id']}")
        print(c["text"][:500])
        break
