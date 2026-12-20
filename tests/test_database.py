import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import database


class DatabaseRestartTests(unittest.TestCase):
    def test_restart_closes_open_session_at_restart_time(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "workplace.db"
            with patch.object(database, "DB_PATH", str(database_path)):
                database.init_db()
                database.log_entry(7, "Manager", current_time=100.0, camera_id="camera-a")

                with patch.object(database.time, "time", return_value=150.0):
                    database.init_db()

                conn = sqlite3.connect(database.DB_PATH)
                try:
                    row = conn.execute(
                        "SELECT entry_time, exit_time FROM events WHERE track_id = 7"
                    ).fetchone()
                finally:
                    conn.close()

        self.assertEqual(row, (100.0, 150.0))


if __name__ == "__main__":
    unittest.main()
