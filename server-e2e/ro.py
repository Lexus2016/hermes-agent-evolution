"""usage: ro.py sessions|schema|markers|integrity DB"""
import sqlite3
import sys

what, db = sys.argv[1], sys.argv[2]
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
if what == "sessions":
    print("\n".join(r[0] for r in con.execute("select id from sessions order by id")))
elif what == "schema":
    print(con.execute("select max(version) from schema_version").fetchone()[0])
elif what == "markers":
    print(con.execute("select count(*) from messages where content like '%HMIG-MARKER-7f3a%'").fetchone()[0])
else:
    print(con.execute("pragma quick_check").fetchone()[0])
