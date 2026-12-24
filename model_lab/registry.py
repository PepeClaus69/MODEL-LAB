import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

class ExperimentRegistry:
    """Transactional local SQLite registry for immutable experiment reports."""
    def __init__(self, path="~/.model-lab/experiments.sqlite3"):
        self.path=Path(path).expanduser()
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS experiments (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset_sha256 TEXT NOT NULL,
                payload TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_experiments_dataset ON experiments(dataset_sha256)")

    def _connect(self):
        db=sqlite3.connect(self.path,timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def save(self, report):
        canonical=json.dumps(report,sort_keys=True,separators=(",",":"),ensure_ascii=False)
        run_id=hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        created=report.get("created_at") or datetime.now(timezone.utc).isoformat()
        dataset=report.get("dataset_sha256","")
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO experiments VALUES (?,?,?,?)",(run_id,created,dataset,canonical))
        return run_id

    def get(self, run_id):
        with self._connect() as db:
            row=db.execute("SELECT payload FROM experiments WHERE run_id=?",(run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, limit=20, dataset_sha256=None):
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        query="SELECT run_id,created_at,dataset_sha256 FROM experiments"
        args=[]
        if dataset_sha256:
            query+=" WHERE dataset_sha256=?"
            args.append(dataset_sha256)
        query+=" ORDER BY created_at DESC,run_id LIMIT ?"
        args.append(limit)
        with self._connect() as db:
            rows=db.execute(query,args).fetchall()
        return [{"run_id":r[0],"created_at":r[1],"dataset_sha256":r[2]} for r in rows]
