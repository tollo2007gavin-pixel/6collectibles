"""Inspect listing backs and request missing corner evidence only after a clean result."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv

from card_runner import ROOT, Settings, load_bank, luna, prepare_back, yellow
from ebay_messages import EbayMessages, ListingUnavailable, available_listing
import photo_quality as quality
import sol_whitening as sol
import requests
from seller_photo_workflow import apply, connect, enqueue, request_text
from seller_reply_intent import interpret, DEFAULT_REPLY_MODEL


def database(folder):
    folder.mkdir(parents=True, exist_ok=True)
    db = connect(folder / "queue.sqlite")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS evidence(listing TEXT PRIMARY KEY, packet TEXT, originals TEXT,
        replies TEXT DEFAULT '{}', result TEXT);

    CREATE TABLE IF NOT EXISTS listing_checks(listing TEXT PRIMARY KEY, assessment TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS message_images(
        listing TEXT, event TEXT, thread TEXT, receipt TEXT, digest TEXT, path TEXT,
        PRIMARY KEY(listing,event,digest));
    CREATE TABLE IF NOT EXISTS sent_pause(id INTEGER PRIMARY KEY, reason TEXT);

    """)
    return db


def listing_detail(client, listing):
    item = f"v1|{listing}|0"
    detail = client.details(item)
    seller = (detail.get("seller") or {}).get("username", "").casefold()
    end = detail.get("itemEndDate")
    if (detail.get("itemId") != item or not seller
            or not yellow.is_near_mint_ungraded(detail)
            or (end and datetime.fromisoformat(end.replace("Z", "+00:00")) <= datetime.now(timezone.utc))):
        raise ValueError("Listing eligibility or seller could not be confirmed")
    return detail, seller


def listing_photos(client, detail, folder):
    settings = Settings(pipeline="api", max_back_photos=24)
    packet = prepare_back(client, detail, {"item_id": detail["itemId"]}, folder, settings)
    manifest = Path(packet["manifest"])
    photos = json.loads(manifest.read_text(encoding="utf-8"))["photos"]
    return packet, [manifest.parent / p["original_file"] for p in photos if p.get("original_file")]


def confirmed_clean(result):
    stages = result.get("stages", [])
    return (result.get("decision") == "clean" and not result.get("error")
            and len(stages) == 1 and stages[0].get("decision") == "clean"
            and not stages[0].get("invalid")
            and result.get("provenance", {}).get("requested_model") == sol.MODEL)


def photo_urls(detail):
    images = [detail.get("image"), *(detail.get("additionalImages") or [])]
    return sorted({image["imageUrl"] for image in images if image and image.get("imageUrl")})


def individual_corners(records):
    # Each of the four positions needs its own distinct close-up. Whole-card
    # views and photos showing two clear corners cannot substitute for singles.
    return {key: row for key, row in corner_views(records).items()
            if sum(row[c] == "clear" for c in quality.CORNERS) == 1}


def inspect_listing_corners(packet, originals):
    context = quality.digest(packet["context"])
    candidates = [path for digest, path in originals.items() if digest != context]
    if len(candidates) < len(quality.CORNERS):
        return {}
    return quality.inspect(candidates, {})


def start(db, listing, client, folder):
    detail, seller = listing_detail(client, listing)
    packet, paths = listing_photos(client, detail, folder / "listing")
    originals = {quality.digest(path): str(path) for path in paths}
    ready = packet.get("ready") and all(packet.get(k) for k in ("context", "sheet", "tips"))
    if ready:
        if Path(packet["context"]) not in {Path(p) for p in paths} or packet.get("card_id", listing) != listing:
            raise ValueError("Listing back does not match this item")
        refs = luna.references(load_bank("luna_references.json"), listing)
    # Reserve before the paid inspection. Never replay an interrupted call automatically.
    with db:
        db.execute("INSERT INTO cases VALUES(?,?,?,NULL)", (listing, seller, "listing_inspecting"))
        db.execute("INSERT INTO listing_checks VALUES(?,?)",
                   (listing, json.dumps({"decision": "in_flight"})))
        db.execute("INSERT INTO evidence(listing,packet,originals) VALUES(?,?,?)",
                   (listing, json.dumps(packet), json.dumps(originals)))
    if ready:
        result = sol.classify(packet["context"], packet["sheet"], packet["tips"], refs)
        status = "listing_rejected" if result["decision"] == "not_clean" else "listing_needs_review"
    else:
        result = dict(decision="not_run", reason=packet.get("reason", "no_viable_back"))
        status = "no_viable_back"
    assets = {}
    if confirmed_clean(result):
        packet["photo_urls"] = photo_urls(detail)
        try:
            packet["listing_views"] = inspect_listing_corners(packet, originals)
            _, assets = quality.choose(individual_corners(packet["listing_views"]))
        except (requests.RequestException, ValueError, OSError, KeyError, TypeError, IndexError, RuntimeError):
            # Do not send a request or replay the paid classification on failure.
            status = "corner_check_failed"
    with db:
        db.execute("UPDATE listing_checks SET assessment=? WHERE listing=?", (json.dumps(result), listing))
        if confirmed_clean(result) and status != "corner_check_failed":
            db.execute("UPDATE evidence SET packet=? WHERE listing=?", (json.dumps(packet), listing))
            if set(assets) == set(quality.CORNERS):
                status = "grading"
                enqueue(db, listing, "listing_whitening", assets)
            elif db.execute("SELECT 1 FROM opted_out WHERE seller=?", (seller,)).fetchone():
                status = "closed"
            else:
                status = "awaiting_reply"
                enqueue(db, listing, "request", {"seller": seller, "text": request_text(db)})
        db.execute("UPDATE cases SET status=? WHERE listing=?", (status, listing))


def assessment(db, listing):
    row = db.execute("SELECT assessment FROM listing_checks WHERE listing=?", (listing,)).fetchone()
    if not row:
        raise ValueError("Legacy case has no October listing verdict. Outreach disabled.")
    return json.loads(row[0])


def matches_listing(data, listing):
    for ref in (data, data.get("reference") or {}):
        if (ref.get("referenceType", "LISTING") != "LISTING"
                or str(ref.get("referenceId", listing)) != listing):
            return False
    return True


def pages(fetch, key):
    offset = 0
    while True:
        page = fetch(offset)
        rows = page.get(key, [])
        total = page["total"]
        if type(total) is not int or total < 0 or not isinstance(rows, list):
            raise ValueError("Invalid inbox page")
        yield from rows
        offset += len(rows)
        if offset >= total:
            return
        if not rows:
            raise ValueError("Incomplete inbox")


def poll(db, api, listing, seller):
    receipt = db.execute("SELECT message FROM receipts WHERE listing=?", (listing,)).fetchone()
    if not receipt:
        return False
    known = db.execute("SELECT thread FROM threads WHERE listing=?", (listing,)).fetchone()
    if known:
        threads = [known[0]]
    else:
        def lookup(offset):
            return api.conversations(offset, reference_type="LISTING", reference_id=listing)
        threads = [c["conversationId"] for c in pages(lookup, "conversations")
                   if matches_listing(c, listing) and
                   str(c.get("referenceId") or (c.get("reference") or {}).get("referenceId")) == listing]

    def stamp(msg):
        return datetime.fromisoformat(msg["createdDate"].replace("Z", "+00:00")).timestamp()

    for thread in threads:
        def get_messages(offset):
            page = api.conversation(thread, offset)
            if page.get("conversationId", thread) != thread or not matches_listing(page, listing):
                raise ValueError("Unexpected eBay conversation")
            return page

        messages = sorted(pages(get_messages, "messages"), key=stamp)
        initial = next((m for m in messages if m["messageId"] == receipt[0]), None)
        if (not initial or initial["recipientUsername"].casefold() != seller
                or not matches_listing(initial, listing) or initial.get("conversationId", thread) != thread):
            continue
        buyer = initial["senderUsername"].casefold()
        if not buyer or buyer == seller:
            continue
        with db:
            if not known:
                db.execute("INSERT INTO threads VALUES(?,?)", (listing, thread))
        for i, msg in enumerate(messages):
            event = msg["messageId"]
            if (msg["senderUsername"].casefold() != seller or msg["recipientUsername"].casefold() != buyer
                    or not matches_listing(msg, listing) or msg.get("conversationId", thread) != thread
                    or stamp(msg) <= stamp(initial) or db.execute(
                        "SELECT 1 FROM events WHERE listing=? AND id=?", (listing, event)).fetchone()):
                continue
            text = msg.get("messageBody") or ""
            media = msg.get("messageMedia") or []
            history = [dict(speaker="seller" if m["senderUsername"].casefold() == seller else "buyer",
                            text=(m.get("messageBody") or "")[:700]) for m in messages[max(0,i-4):i]]
            intent = interpret(DEFAULT_REPLY_MODEL, text, history, bool(media)) if text.strip() else "other"
            apply(db, dict(type="reply", listing=listing, seller=seller, id=event, thread=thread,
                           received_at=stamp(msg), text=text, media=media, intent=intent))
        return True
    return False


def message_sources(db, listing, folder):
    images = {}
    rows = db.execute("""SELECT m.* FROM message_images m
        JOIN receipts r ON r.listing=m.listing AND r.message=m.receipt
        JOIN threads t ON t.listing=m.listing AND t.thread=m.thread
        JOIN attachments a ON a.listing=m.listing AND a.event=m.event
        WHERE m.listing=? ORDER BY m.rowid""", (listing,))
    for row in rows:
        path = Path(row["path"])
        if (path.resolve().parent != folder.resolve() or path.stem != row["digest"]
                or quality.digest(path) != row["digest"]):
            raise ValueError("Attachment identity check failed")
        images.setdefault(row["digest"], dict(row))
    return images


def corner_views(records):
    return {key: value for key, value in records.items() if value["kind"] == "closeup"}


def collect(db, listing, seller, folder):
    row = db.execute("SELECT originals,replies,thread,message FROM evidence JOIN threads USING(listing) "
                     "JOIN receipts USING(listing) WHERE listing=?", (listing,)).fetchone()
    records = json.loads(row["replies"])
    for event, raw in db.execute("SELECT event,media FROM attachments WHERE listing=?", (listing,)).fetchall():
        if db.execute("SELECT 1 FROM message_images WHERE listing=? AND event=?", (listing,event)).fetchone():
            continue
        images = [m for m in json.loads(raw) if m.get("mediaType") == "IMAGE"]
        files = [quality.fetch_attachment(m, folder) for m in images]
        with db:
            for path in files:
                digest = quality.digest(path)
                if db.execute("SELECT 1 FROM message_images WHERE digest=? AND listing<>?",
                              (digest,listing)).fetchone():
                    raise ValueError("Photo already received for another listing")
                db.execute("INSERT OR IGNORE INTO message_images VALUES(?,?,?,?,?,?)",
                           (listing, event, row["thread"], row["message"], digest, path))
    sources = message_sources(db, listing, folder)
    if not sources:
        return
    originals = json.loads(row["originals"])
    records = quality.inspect([m["path"] for key, m in sources.items() if key not in originals], records)
    for digest, record in records.items():
        record["source"] = sources[digest]
    _, assets = quality.choose(corner_views(records))
    with db:
        db.execute("UPDATE evidence SET replies=? WHERE listing=?", (json.dumps(records), listing))
        if len(assets) == 4:
            apply(db, dict(type="reply", id="verified-photos", listing=listing, seller=seller,
                           verified_corners=assets))


def dispatch(db, listing, seller, client, api):
    if not confirmed_clean(assessment(db, listing)):
        raise ValueError("October Sol has not cleared this listing")
    if db.execute("SELECT 1 FROM sent_pause").fetchone():
        return
    try:
        _send_pending(db, listing, seller, client, api)
    except requests.HTTPError as error:
        # Account or API limits can surface as 4xx responses. Hold all further
        # sends until the operator checks the rejection. Continue inbox reads.
        with db:
            db.execute("INSERT OR REPLACE INTO sent_pause VALUES(1,?)",
                       ("eBay HTTP " + str(error.response.status_code),))
        raise


def _send_pending(db, listing, seller, client, api):
    for kind, raw in db.execute("SELECT kind,payload FROM jobs WHERE listing=? AND status='pending' "
                                "AND kind IN ('request','clarification')", (listing,)).fetchall():
        if kind == "request" and api.has_conversation(reference_type="LISTING", reference_id=listing):
            with db:
                db.execute("UPDATE jobs SET status='existing_conversation' WHERE listing=? AND kind=?",
                           (listing, kind))
            continue
        payload = json.loads(raw)
        packet = json.loads(db.execute("SELECT packet FROM evidence WHERE listing=?", (listing,)).fetchone()[0])
        try:
            detail = available_listing(client, listing, seller)
            if not yellow.is_near_mint_ungraded(detail) or (kind == "request" and payload["seller"] != seller):
                raise ListingUnavailable("Listing condition or recipient changed")
        except ListingUnavailable:
            hold = "listing_unavailable"
        else:
            # Do not send a stale draft if the seller has since added photos.
            hold = None if packet.get("photo_urls") == photo_urls(detail) else "photos_need_review"
        if hold:
            with db:
                db.execute("UPDATE jobs SET status=? WHERE listing=? AND kind=? AND status='pending'",
                           (hold, listing, kind))
                db.execute("UPDATE cases SET status=? WHERE listing=?", (hold, listing))
            return
        with db:
            if not db.execute("UPDATE jobs SET status='sending' WHERE listing=? AND kind=? AND status='pending'",
                              (listing, kind)).rowcount:
                continue
        # Persist reservation before network I/O. An uncertain send requires reconciliation.
        receipt = api.perform(listing, kind, payload)
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", receipt.get("messageId") or ""):
            raise ValueError("Unconfirmed send")
        with db:
            if kind == "request":
                db.execute("INSERT INTO receipts VALUES(?,?)", (listing, receipt["messageId"]))
            db.execute("UPDATE jobs SET status='sent' WHERE listing=? AND kind=?", (listing, kind))


def finish(db, listing, folder):
    row = db.execute("SELECT * FROM evidence JOIN jobs USING(listing) WHERE listing=? "
                     "AND kind IN ('final_whitening','listing_whitening') AND status='pending'", (listing,)).fetchone()
    if not row:
        return
    kind = row["kind"]
    refs = luna.references(load_bank("luna_references.json"), listing)
    assets = json.loads(row["payload"])
    if kind == "listing_whitening":
        records = individual_corners(json.loads(row["packet"])["listing_views"])
        originals = json.loads(row["originals"])
        for digest, record in records.items():
            if originals.get(digest) != record["path"] or quality.digest(record["path"]) != digest:
                raise ValueError("Listing close-up identity check failed")
    else:
        records = corner_views(json.loads(row["replies"]))
        verified = message_sources(db, listing, folder)
        for key, record in records.items():
            if (key not in verified or verified[key] != record.get("source")
                    or verified[key]["path"] != record["path"]):
                raise ValueError("Evidence is not from this seller reply")
    if set(assets) != set(quality.CORNERS) or assets != quality.choose(records)[1]:
        raise ValueError("Corner assignment changed")
    with db:
        if not db.execute("UPDATE jobs SET status='inspecting' WHERE listing=? AND kind=? "
                          "AND status='pending'", (listing, kind)).rowcount:
            return
    assets = {corner: assets[corner] for corner in quality.CORNERS}
    result = quality.grade({}, records, assets, refs)
    result["phase"] = 2
    result["corner_source"] = "listing" if kind == "listing_whitening" else "seller_reply"
    if kind == "final_whitening":
        result["corner_messages"] = {corner: verified[quality.digest(path)]["event"]
                                     for corner, path in assets.items()}
    result["assets"] = assets
    status = "graded" if result["decision"] in ("clean", "not_clean") else "needs_review"
    with db:
        db.execute("UPDATE evidence SET result=? WHERE listing=?", (json.dumps(result), listing))
        db.execute("UPDATE jobs SET status=? WHERE listing=? AND kind=?", (status, listing, kind))
        db.execute("UPDATE cases SET status=? WHERE listing=?", (status, listing))


def step(db, listing, client, folder, api=None, send=False):
    folder.mkdir(parents=True, exist_ok=True)
    def case():
        return db.execute("SELECT * FROM cases WHERE listing=?", (listing,)).fetchone()
    if not case():
        start(db, listing, client, folder)
    first = assessment(db, listing)
    seller = case()["seller"]
    if case()["status"] == "awaiting_reply":
        requested = db.execute("SELECT 1 FROM receipts WHERE listing=?", (listing,)).fetchone()
        if api is None and (requested or send):
            api = EbayMessages.configured("production")
        if requested and api and poll(db, api, listing, seller):
            if case()["status"] == "awaiting_reply":
                collect(db, listing, seller, folder)
                if send:
                    dispatch(db, listing, seller, client, api)
        elif not requested and send:
            dispatch(db, listing, seller, client, api)
    finish(db, listing, folder)
    row = db.execute("SELECT * FROM evidence WHERE listing=?", (listing,)).fetchone()
    replies = json.loads(row["replies"])
    listing_views = json.loads(row["packet"]).get("listing_views", {})
    job = db.execute("SELECT payload FROM jobs WHERE listing=? AND kind='request'", (listing,)).fetchone()
    report = dict(listing=listing, status=case()["status"], due=case()["due"],
                  jobs=dict(db.execute("SELECT kind,status FROM jobs WHERE listing=?", (listing,))),
                  mode="october_clean_first", listing_result=first, request_text=json.loads(job[0])["text"] if job else None,
                  listing_quality=quality.choose(individual_corners(listing_views))[0],
                  listing_sources=listing_views, reply_quality=quality.choose(corner_views(replies))[0], reply_sources=replies,
                  result=json.loads(row["result"]) if row["result"] else None)
    if not report["result"] and report["status"] == "awaiting_reply":
        if report["jobs"].get("request") != "sent":
            report["status"] = "request_" + report["jobs"]["request"]
        elif replies:
            report["status"] = "insufficient_seller_photos"
    pause = db.execute("SELECT reason FROM sent_pause").fetchone()
    if pause:
        report["send_pause"] = pause[0]
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_summary(root):
    reports = sorted(root.glob("[0-9]*/report.json"))
    path = root / "summary.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Listing", "Listing verdict", "Status", "Clear seller corners",
                         "Phase", "Corner verdict", "Scope", "Message request", "Clear listing corners", "Corner source"])
        for report in reports:
            record = json.loads(report.read_text(encoding="utf-8"))
            if record.get("mode") != "october_clean_first":
                continue
            result = record["result"] or {}
            count = list(record["reply_quality"].values()).count("clear")
            writer.writerow([record["listing"], record["listing_result"]["decision"], record["status"], count, result.get("phase"),
                             result.get("decision"), result.get("scope"), record["jobs"].get("request"),
                             list(record.get("listing_quality", {}).values()).count("clear"), result.get("corner_source")])


def centering_passes(folder):
    state = json.loads((Path(folder) / "_audit" / "run.json").read_text(encoding="utf-8-sig"))
    if state["settings"]["pipeline"] != "centering" or state["settings"]["source"] != "ebay":
        raise ValueError("Expected a centering-only eBay run")
    for row in state["records"]:
        item = re.fullmatch(r"v1[|]([0-9]{12})[|]0", row["item_id"])
        if item and row.get("accepted") is True and row.get("centering_gate", {}).get("accepted") is True:
            yield item[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listings", nargs="*", help="Selected 12-digit eBay item numbers")
    parser.add_argument("--from-run", help="Use passing listings from this centering-only results folder")
    parser.add_argument("--send", action="store_true", help="Allow real eBay messages for these items")
    parser.add_argument("--resume-sends", action="store_true", help="Clear the queue-wide pause after resolving an eBay rejection")
    parser.add_argument("--watch", action="store_true", help="Check for replies every five minutes")
    parser.add_argument("--env-file", default=ROOT / ".env")
    args = parser.parse_args()
    if args.from_run:
        args.listings.extend(centering_passes(args.from_run))
    if not args.listings or not all(re.fullmatch("[0-9]{12}", item) for item in args.listings):
        parser.error("Enter 12-digit eBay listing IDs")
    load_dotenv(args.env_file)
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY in your private settings file")
    root = ROOT / "outputs" / "two_phase"
    db = database(root)
    if args.resume_sends:
        if not args.send:
            parser.error("Use --resume-sends together with --send")
        with db:
            db.execute("DELETE FROM sent_pause")
    print("Reports:", root)
    print("Live messaging enabled" if args.send else "Messaging disabled. Vision calls may incur charges.")
    failed = False
    try:
        while True:
            client = yellow.EbayClient(ROOT)
            waiting = False
            try:
                for listing in dict.fromkeys(args.listings):
                    try:
                        report = step(db, listing, client, root / listing, send=args.send)
                        if report.get("send_pause"):
                            print("Sends paused until reviewed:", report["send_pause"])
                        if report["status"] == "request_pending" and not args.watch:
                            print(listing, report["request_text"])
                        result = report["result"] or {}
                        print(listing, report["listing_result"]["decision"], report["status"], result.get("decision", ""), result.get("scope", ""),
                              report["jobs"], flush=True)
                        waiting |= report["status"] in ("awaiting_reply", "insufficient_seller_photos")
                    except Exception as exc:
                        pause = db.execute("SELECT reason FROM sent_pause").fetchone()
                        if pause:
                            print("Sends paused until reviewed:", pause[0])
                        print(listing, type(exc).__name__, "Check credentials, downloads and saved jobs before retrying.",
                              flush=True)
                        failed = True
            finally:
                client.close()
            try:
                write_summary(root)
            except PermissionError:
                print("Close summary.csv to allow updates. Individual reports are still available.")
            if not args.watch or not waiting:
                break
            time.sleep(300)
    finally:
        db.close()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
