"""Persistent seller-photo routing. Ingest trusted pipeline events, emit pending work."""
import json
import re
import secrets
import sqlite3

CORNERS = {"TL", "TR", "BL", "BR"}
REQUESTS = [
    greeting + " " + request + " " + thanks
    for greeting in ("Hi!", "Hello!", "Hi there!")
    for request in (
        "Could you send a sharp close-up of each of the four back corners, including the curved edges?",
        "Could I see all four back corners up close, one photo per corner with the edges in focus?",
        "Would you mind sending four clear close-ups, one of each back corner with the edge visible?",
        "Could you share a focused photo of each of the four back corners showing the full curve?",
    )
    for thanks in ("Thanks!", "Thank you!", "Much appreciated!")
]


def request_text(db):
    recent = {json.loads(row[0])["text"] for row in db.execute(
        "SELECT payload FROM jobs WHERE kind='request' ORDER BY rowid DESC LIMIT ?",
        (len(REQUESTS)-1,))}
    return secrets.choice([text for text in REQUESTS if text not in recent])


def connect(path):
    db = sqlite3.connect(path, isolation_level="IMMEDIATE")
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS cases(listing TEXT PRIMARY KEY,seller TEXT NOT NULL,status TEXT NOT NULL,due REAL);
    CREATE TABLE IF NOT EXISTS opted_out(seller TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS receipts(listing TEXT PRIMARY KEY,message TEXT UNIQUE);
    CREATE TABLE IF NOT EXISTS attachments(listing TEXT,event TEXT,media TEXT,PRIMARY KEY(listing,event));
    CREATE TABLE IF NOT EXISTS threads(listing TEXT PRIMARY KEY, thread TEXT UNIQUE);
    CREATE TABLE IF NOT EXISTS events(listing TEXT,id TEXT,PRIMARY KEY(listing,id));
    CREATE TABLE IF NOT EXISTS photos(listing TEXT,corner TEXT,asset TEXT,PRIMARY KEY(listing,corner));
    CREATE TABLE IF NOT EXISTS jobs(listing TEXT,kind TEXT,payload TEXT,status TEXT DEFAULT 'pending',PRIMARY KEY(listing,kind));
    -- Retire old reminder schedules without touching receipts or uncertain sends.
    UPDATE jobs SET status='cancelled' WHERE status='pending' AND kind IN ('followup','archive');
    UPDATE cases SET status='awaiting_reply', due=NULL WHERE status='archived';
    UPDATE cases SET due=NULL WHERE due IS NOT NULL;
    """)
    return db


def enqueue(db, listing, kind, payload):
    db.execute("INSERT OR IGNORE INTO jobs(listing,kind,payload) VALUES(?,?,?)",
               (listing, kind, json.dumps(payload)))


def apply(db, e):
    listing, seller, event = (e[k] for k in ("listing","seller","id"))
    if not all(isinstance(v,str) and v.strip() for v in (listing,seller,event)):
        raise ValueError("Missing listing, seller or event ID")
    with db:
        if not db.execute("INSERT OR IGNORE INTO events VALUES(?,?)",(listing,event)).rowcount:
            return
        row = db.execute("SELECT * FROM cases WHERE listing=?", (listing,)).fetchone()
        if e["type"]!="reply" or row is None or row["seller"]!=seller:
            raise ValueError("Reply does not match case")
        text = " ".join(e.get("text","").lower().replace("’","'").split())
        opt_out = re.search(r"\b(?:stop (?:messaging|contacting)|leave me alone|(?:don't|do not|never) (?:message|contact)(?: me)?|no more messages)\b",text)
        intent=e.get("intent")
        if opt_out or intent=="stop_contact":
            db.execute("INSERT OR IGNORE INTO opted_out VALUES(?)",(seller,))
            db.execute("UPDATE jobs SET status='cancelled' WHERE listing IN (SELECT listing FROM cases WHERE seller=?) AND kind IN ('request','followup','archive','clarification') AND status='pending'",(seller,))
            db.execute("UPDATE cases SET status='closed',due=NULL WHERE seller=? AND status IN ('awaiting_reply','archived')",(seller,))
            return
        if row["status"] in ("closed","grading","graded"):
            return
        if e.get("thread"):
            stored = db.execute("SELECT thread FROM threads WHERE listing=?",(listing,)).fetchone()
            if stored and stored["thread"]!=e["thread"]:
                raise ValueError("Unexpected conversation")
            if not stored:
                db.execute("INSERT INTO threads VALUES(?,?)",(listing,e["thread"]))
        if e.get("media"):
            db.execute("INSERT INTO attachments VALUES(?,?,?)",(listing,event,json.dumps(e.get("media") or [])))

        refusal = re.search(r"\b(no thanks|no thank you|stop messaging|leave me alone|not interested|won't send|do not contact|pictures are enough)\b",text) or re.fullmatch(r"\s*(no|nope|nah)[.!\s]*",text)
        if refusal or intent=="decline":
            status = "closed"
        else:
            # Only upstream listing-matched, quality-checked corner assets belong here.
            for corner, asset in e.get("verified_corners",{}).items():
                if corner not in CORNERS or not isinstance(asset,str) or not asset.strip():
                    raise ValueError("Invalid verified corner")
                db.execute("INSERT OR REPLACE INTO photos VALUES(?,?,?)",(listing,corner,asset))
            assets = dict(db.execute("SELECT corner,asset FROM photos WHERE listing=?",(listing,)))
            if set(assets)==CORNERS:
                enqueue(db,listing,"final_whitening",assets)
                status = "grading"
            else:
                status = "awaiting_reply"
                db.execute("UPDATE jobs SET status='cancelled' WHERE listing=? AND kind IN ('followup','archive','clarification') AND status='pending'",(listing,))
        if (intent=="ask_which_photos" and status=="awaiting_reply" and e.get("thread")
                and not e.get("media") and not e.get("verified_corners")):
            enqueue(db,listing,"clarification",{"thread":e["thread"],"text":"One clear close-up of each back corner would help: top left, top right, bottom left, and bottom right. Please include the curved edge in each photo. Thank you."})
        db.execute("UPDATE cases SET status=?,due=NULL WHERE listing=?",(status,listing))
        if status in ("closed","grading","graded"):
            db.execute("UPDATE jobs SET status='cancelled' WHERE listing=? AND kind IN ('request','followup','archive','clarification') AND status='pending'",(listing,))
