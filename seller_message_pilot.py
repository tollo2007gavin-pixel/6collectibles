"""Screen real eBay listings and optionally send one reviewed photo request."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

import cv2
from dotenv import load_dotenv
import requests

from card_runner import ROOT, Settings, prepare_back, run, yellow
from card_utils import whitening_score
from ebay_messages import EbayMessages, available_listing

RESULTS = ROOT / "outputs" / "seller_message_pilot"
REQUEST = "Hi, could you send a sharp close-up of each of the four back corners of this card? Please include the curved edges in focus. Thank you!"


def gate(packet):
    if not packet.get("ready"):
        return "hold_no_validated_back", None
    manifest = Path(packet["manifest"])
    photos = json.loads(manifest.read_text(encoding="utf-8"))["photos"]
    selected = next((p for p in photos if p.get("original_file") == Path(packet["context"]).name), None)
    if not selected:
        return "hold_no_validated_back", None
    pixels = cv2.imread(str(manifest.parent / selected["file"]))
    if pixels is None:
        return "hold_no_validated_back", None
    score = whitening_score(pixels)["max"]
    if math.isfinite(score) and score <= 0.003:
        return "passes_obvious_whitening_gate", score
    if math.isfinite(score) and score >= 0.08:
        return "hold_possible_obvious_whitening", score
    return "hold_inconclusive", score if math.isfinite(score) else None


def screen(count, border):
    def inspect(client, detail, row, audit, settings):
        packet = prepare_back(client, detail, row, audit, settings)
        row["obvious_whitening_gate"], row["whitening_fraction"] = gate(packet)
        return packet

    out = run(Settings(pipeline="detection", border_type=border, max_listings=count,
                       max_candidates_per_card=30, random_seed=None,
                       output_root=str(RESULTS / "listing_reviews")), preparer=inspect)
    state = json.loads((out / "_audit" / "run.json").read_text(encoding="utf-8"))
    rows = [dict(listing=row["item_id"], gate=row.get("obvious_whitening_gate", "hold_processing_error"),
                 score=row.get("whitening_fraction")) for row in state["records"]]
    (RESULTS / "screen.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return ["Listing | Obvious whitening gate | Score", "--- | --- | ---"] + [
        f"{row['listing']} | {row['gate']} | {row['score']}" for row in rows
    ]


def reserve(kind, key):
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    ref = f"refs/tags/seller-message-pilot/{kind}/{digest}"
    response = requests.post(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/git/refs",
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                 "Accept": "application/vnd.github+json"},
        json={"ref": ref, "sha": os.environ["GITHUB_SHA"]}, timeout=30,
    )
    if response.status_code != 201:
        raise ValueError(f"GitHub could not reserve this {kind} (HTTP {response.status_code}). "
                         "A prior attempt may already exist.")


def send(listing, confirmed):
    validate_send(listing, confirmed)
    item_id = f"v1|{listing}|0"
    client = yellow.EbayClient(ROOT)
    try:
        detail = client.details(item_id)
        seller = (detail.get("seller") or {}).get("username")
        end = detail.get("itemEndDate")
        if end:
            from datetime import datetime, timezone
            if datetime.fromisoformat(end.replace("Z", "+00:00")) <= datetime.now(timezone.utc):
                raise ValueError("eBay reports that the listing has ended")
        if detail.get("itemId") != item_id or not seller or not yellow.is_near_mint_ungraded(detail):
            raise ValueError("eBay could not confirm an eligible ungraded near-mint listing and seller")
        packet = prepare_back(client, detail, {"item_id": item_id}, RESULTS / "send_review",
                              Settings(pipeline="detection", max_back_photos=24))
        decision, score = gate(packet)
        if decision != "passes_obvious_whitening_gate":
            raise ValueError(f"Listing held by the obvious whitening gate ({decision}, score {score})")
    finally:
        client.close()

    return send_request(listing, seller, require_near_mint=True)


def validate_send(listing, confirmed):
    if os.getenv("GITHUB_ACTIONS") != "true" or os.getenv("GITHUB_REF") != "refs/heads/main":
        raise ValueError("Run the live send from the GitHub Actions workflow on main")
    if not confirmed or not re.fullmatch(r"[0-9]{12}", listing):
        raise ValueError("Enter one 12-digit listing ID and confirm that sharper photos are needed")


def send_direct(listing, seller, confirmed):
    validate_send(listing, confirmed)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", seller):
        raise ValueError("Enter the exact eBay username of the seller on the listing")
    return send_request(listing, seller)


def send_request(listing, seller, *, require_near_mint=False):
    api = EbayMessages.configured("production")
    if api.has_conversation(other_party_username=seller) or api.has_conversation(
        reference_type="LISTING", reference_id=listing
    ):
        raise ValueError("An eBay conversation already exists for this seller or listing")
    client = yellow.EbayClient(ROOT)
    try:
        detail = available_listing(client, listing, seller)
        if require_near_mint and not yellow.is_near_mint_ungraded(detail):
            raise ValueError("Listing condition changed")
    finally:
        client.close()
    reserve("seller", seller.casefold())
    reserve("listing", listing)
    try:
        response = api.perform(listing, "request", {"seller": seller, "text": REQUEST})
        receipt = response.get("messageId")
        if not isinstance(receipt, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", receipt):
            raise ValueError("Missing or invalid message receipt")
    except (requests.RequestException, ValueError, AttributeError) as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        detail = f" (HTTP {status})" if status else ""
        raise ValueError(f"eBay send did not return a confirmed receipt{detail}. "
                         "Check Sent Messages before taking any further action.") from None
    return [f"eBay accepted a photo request for listing **{listing}**. Receipt ID: `{receipt}`."]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "check", "send", "direct"))
    parser.add_argument("--count", type=int, choices=range(1, 21), default=5)
    parser.add_argument("--border", choices=("yellow", "gx", "all"), default="yellow")
    parser.add_argument("--listing", default="")
    parser.add_argument("--seller", default="")
    parser.add_argument("--photos-needed", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "check":
            EbayMessages.configured("production").has_conversation()
            lines = ["eBay accepted a read-only Production Message API request."]
        elif args.mode == "screen":
            lines = screen(args.count, args.border)
        elif args.mode == "direct":
            lines = send_direct(args.listing, args.seller, args.photos_needed)
        else:
            lines = send(args.listing, args.photos_needed)
    except requests.HTTPError as error:
        raise SystemExit(f"eBay returned HTTP {error.response.status_code}.") from None
    except requests.RequestException:
        raise SystemExit("The network request failed. Check service availability.") from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(report)


if __name__ == "__main__":
    main()
