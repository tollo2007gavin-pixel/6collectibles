import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import two_phase as pipeline
import photo_quality as q
import seller_message_pilot as pilot
import requests
from ebay_messages import EbayMessages, ListingUnavailable, available_listing


def active(item):
    return dict(itemId=item, seller={"username": "Seller"}, conditionId="4000",
                conditionDescriptors=[dict(name="Card Condition", values=[dict(content="Near Mint or better")])],
                itemEndDate="2099-01-01T00:00:00Z",
                estimatedAvailabilities=[dict(estimatedAvailabilityStatus="IN_STOCK", estimatedAvailableQuantity=1)])


def rating(clear=(), kind="closeup", edges="limited"):
    return dict(kind=kind, reason="fixture", edges=edges,
                **{k: "clear" if k in clear else "limited" for k in q.CORNERS})


def image(i):
    out = io.BytesIO()
    Image.new("RGB", (30, 30), (i, 0, 255)).save(out, "PNG")
    return out.getvalue()


class AvailabilityTests(unittest.TestCase):
    listing = "123456789012"

    def test_confirmed_stock_required(self):
        client = Mock()
        item = f"v1|{self.listing}|0"
        for fields in [
            dict(itemId="different"), dict(seller=dict(username="someone_else")),
            dict(itemEndDate="2020-01-01T00:00:00Z"), dict(itemEndDate="unknown"),
            dict(itemStartDate="2098-01-01T00:00:00Z"), dict(estimatedAvailabilities=None),
            dict(estimatedAvailabilities=[dict(estimatedAvailabilityStatus="OUT_OF_STOCK")]),
            dict(estimatedAvailabilities=[dict(estimatedAvailabilityStatus="UNKNOWN")]),
            dict(estimatedAvailabilities=[dict(estimatedAvailabilityStatus="IN_STOCK", estimatedAvailableQuantity=0)]),
        ]:
            with self.subTest(fields=fields):
                client.details.return_value = dict(active(item), **fields)
                with self.assertRaises(ListingUnavailable):
                    available_listing(client, self.listing, "seller")
        client.details.return_value = dict(active(item), estimatedAvailabilities=[
            dict(estimatedAvailabilityStatus="IN_STOCK")])
        self.assertEqual(available_listing(client, self.listing, "seller")["itemId"], item)

    def test_direct_pilot_rechecks_before_reservation(self):
        with patch.object(pilot, "validate_send"), patch.object(pilot, "reserve") as reserve, \
                patch.object(pilot.yellow, "EbayClient") as client, \
                patch.object(EbayMessages, "configured") as configured:
            api = configured.return_value
            api.has_conversation.return_value = False
            client.return_value.details.side_effect = active
            with self.assertRaises(ListingUnavailable):
                pilot.send_direct(self.listing, "other_seller", True)
            reserve.assert_not_called()
            api.perform.assert_not_called()
            api.perform.return_value = {"messageId":"receipt"}
            pilot.send_direct(self.listing, "seller", True)
            self.assertEqual(client.return_value.details.call_count, 2)
            api.perform.assert_called_once()

    def test_transport_refuses_old_reminder(self):
        api = EbayMessages("offline", "sandbox")
        self.addCleanup(api.http.close)
        with patch.object(api.http, "post") as post:
            with self.assertRaises(ValueError):
                api.perform(self.listing, "followup", {"thread":"a", "text":"old"})
            post.assert_not_called()


class RoutingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = pipeline.database(self.root)
        self.addCleanup(self.db.close)
        self.listing = "123456789012"
        self.client = Mock()
        self.api = Mock()
        self.api.has_conversation.return_value = False
        self.api.perform.return_value = {"messageId": "request1"}
        self.api.conversations.return_value = dict(total=1, conversations=[
            dict(conversationId="a", referenceId=self.listing)])
        self.msgs = [dict(messageId="request1", senderUsername="buyer", recipientUsername="seller",
                          createdDate="2026-01-01T00:00:00Z")]
        self.api.conversation.side_effect = lambda *_: dict(total=len(self.msgs), messages=self.msgs)
        self.path = self.root / "original.png"
        self.path.write_bytes(image(0))
        self.packet = dict(ready=True, context=str(self.path), tips=str(self.path), sheet=str(self.path))
        self.client.details.side_effect = active
        self.real_photos = pipeline.listing_photos
        self.photos = self.patch("two_phase.listing_photos", return_value=(self.packet, [self.path]))
        self.real_sol = pipeline.sol.classify
        self.first = self.patch("sol_whitening.classify", return_value={
            "decision":"clean", "stages":[{"decision":"clean"}],
            "provenance":{"requested_model":"gpt-6-sol"}})
        self.intent = self.patch("two_phase.interpret", return_value="other")
        self.post = self.patch("providers._post", side_effect=self.check)
        self.sol = self.patch("luna_whitening.call", return_value=dict(decision="clean", cost_usd=.03))
        self.get = self.patch("photo_quality.requests.get", side_effect=self.download)
        self.patch("os.environ", {"OPENAI_API_KEY": "offline"})
        self.ratings = [rating(kind="full")]

    def patch(self, key, *args, **kwargs):
        p = patch(key, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def check(self, url, body, headers):
        keys = body["response_format"]["json_schema"]["schema"]["required"]
        result = {key: self.ratings.pop(0) for key in keys}
        return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(result)))])

    def download(self, url, **kwargs):
        self.assertFalse(kwargs["allow_redirects"])
        response = Mock(status_code=200)
        response.iter_content.return_value = [image(int(url.split("/")[-1]))]
        result = Mock()
        result.__enter__ = Mock(return_value=response)
        result.__exit__ = Mock(return_value=False)
        return result

    def reply(self, *ids, text="", sender="seller"):
        self.msgs.append(dict(messageId=str(len(self.msgs)), senderUsername=sender, recipientUsername="buyer",
                              createdDate=f"2026-01-01T00:0{len(self.msgs)}:00Z", messageBody=text,
                              messageMedia=[dict(mediaType="IMAGE", mediaUrl=f"https://i.ebayimg.com/{i}")
                                            for i in ids]))

    def step(self, send=True):
        return pipeline.step(self.db, self.listing, self.client, self.root, self.api, send)

    def actions(self):
        return [c.args[1] for c in self.api.perform.call_args_list]

    def test_request_after_clean_without_luna_screen(self):
        draft = self.step(False)["request_text"]
        self.assertEqual(self.step()["request_text"], draft)
        self.assertEqual(self.actions(), ["request"])
        self.assertEqual(self.api.perform.call_args.args[2]["text"], draft)
        self.assertIn("four", draft)
        self.photos.assert_called_once()
        self.first.assert_called_once()
        self.post.assert_not_called()
        self.sol.assert_not_called()

    def test_same_seller_two_items(self):
        first = self.step()
        self.listing = "111111111112"
        self.api.perform.return_value = {"messageId":"request2"}
        second = self.step()
        self.assertNotEqual(first["request_text"], second["request_text"])
        self.assertEqual(self.actions(), ["request","request"])
        self.api.has_conversation.assert_called_with(reference_type="LISTING", reference_id=self.listing)

    def test_partials_repeated_wrong_sender_and_restart(self):
        self.assertEqual(self.step(False)["status"], "request_pending")
        self.assertFalse(self.actions())
        self.step()
        self.reply(9, sender="other")
        self.reply(1,1,2,3,4)
        self.ratings = [rating([c]) for c in ("TL","TR","BL")] + [rating()]
        self.assertEqual(self.step()["status"], "insufficient_seller_photos")
        self.sol.assert_not_called()
        self.assertEqual(self.get.call_count, 5)
        self.db.close()
        self.db = pipeline.database(self.root)
        self.addCleanup(self.db.close)
        self.reply(5)
        self.ratings = [rating(["BR"])]
        result = self.step()["result"]
        self.assertEqual((result["phase"], result["scope"]), (2,"corners_only"))
        self.assertEqual(Path(result["assets"]["BR"]).read_bytes(), image(5))
        self.step()
        self.assertEqual(self.actions(), ["request"])
        self.sol.assert_called_once()
        body = self.sol.call_args.args[0]
        self.assertEqual(body["prompt_cache_options"], {"mode":"explicit"})
        self.assertEqual(body["model"], "gpt-6-sol")
        self.assertEqual(sum(p["type"] == "image_url" for p in body["messages"][1]["content"]), 12)

    def test_decline(self):
        self.step()
        self.reply(text="No thanks")
        self.assertEqual(self.step()["status"], "closed")
        self.assertEqual(self.actions(), ["request"])

    def test_promise_never_reminds_or_archives(self):
        self.step()
        self.intent.return_value = "promise_photos"
        self.reply(text="I'll take pictures later")
        self.assertIsNone(self.step()["due"])
        self.assertEqual(self.step()["status"], "awaiting_reply")
        self.reply(1,2,3,4)
        self.ratings = [rating([c]) for c in q.CORNERS]
        self.assertEqual(self.step()["result"]["corner_source"], "seller_reply")
        self.assertEqual(self.actions(), ["request"])

    def test_old_reminders_cancelled_on_restart(self):
        self.step()
        with self.db:
            self.db.execute("UPDATE cases SET status='archived',due=1")
            for kind in ("archive", "followup"):
                pipeline.enqueue(self.db, self.listing, kind, {})
        self.db.close()
        self.db = pipeline.database(self.root)
        self.addCleanup(self.db.close)
        report = self.step()
        self.assertIsNone(report["due"])
        self.assertEqual(report["status"], "awaiting_reply")
        self.assertEqual(report["jobs"], dict(request="sent", archive="cancelled", followup="cancelled"))
        self.assertEqual(self.actions(), ["request"])

    def test_draft_rechecked_before_first_send(self):
        self.step(False)
        self.assertEqual(self.client.details.call_count, 1)
        self.client.details.side_effect = lambda item: dict(active(item), estimatedAvailabilities=[])
        self.assertEqual(self.step()["status"], "listing_unavailable")
        self.assertEqual(self.client.details.call_count, 2)
        self.step()
        self.api.perform.assert_not_called()

    def test_sold_before_clarification(self):
        self.step()
        self.intent.return_value = "ask_which_photos"
        self.reply(text="Which views?")
        self.client.details.side_effect = requests.HTTPError(response=Mock(status_code=404))
        self.assertEqual(self.step()["status"], "listing_unavailable")
        self.assertEqual(self.actions(), ["request"])
        self.assertIsNone(self.db.execute("SELECT 1 FROM sent_pause").fetchone())

    def test_clarification_when_asked_and_still_active(self):
        self.step()
        self.intent.return_value = "ask_which_photos"
        self.reply(text="Which views?")
        self.step()
        self.step()
        self.assertEqual(self.actions(), ["request", "clarification"])
        self.assertEqual(self.client.details.call_count, 3)

    def test_changed_photos_hold_stale_draft(self):
        self.step(False)
        self.client.details.side_effect = lambda item: dict(active(item), additionalImages=[{"imageUrl":"new"}])
        self.assertEqual(self.step()["status"], "photos_need_review")
        self.api.perform.assert_not_called()

    def test_old_draft_without_photo_check_is_held(self):
        self.step(False)
        with self.db:
            self.db.execute("UPDATE evidence SET packet='{}'")
        self.assertEqual(self.step()["status"], "photos_need_review")
        self.api.perform.assert_not_called()

    def test_changed_condition_prevents_send(self):
        self.step(False)
        self.client.details.side_effect = lambda item: dict(active(item), conditionId="2750")
        self.assertEqual(self.step()["status"], "listing_unavailable")
        self.api.perform.assert_not_called()

    def test_availability_timeout_never_dispatches(self):
        self.step(False)
        self.client.details.side_effect = requests.Timeout()
        with self.assertRaises(requests.Timeout):
            self.step()
        self.api.perform.assert_not_called()
        self.assertEqual(self.step(False)["status"], "request_pending")

    def listing_images(self, *ids):
        paths = [self.path]
        for i in ids:
            path = self.root / f"photo{i}.png"
            path.write_bytes(image(i))
            paths.append(path)
        self.photos.return_value = (self.packet, paths)

    def test_individual_listing_corners_skip_messaging(self):
        self.listing_images(1,2,3,4,4)
        self.ratings = [rating([c]) for c in reversed(q.CORNERS)]
        self.sol.return_value = dict(decision="not_clean", cost_usd=.03)
        report = self.step()
        self.assertEqual(report["result"]["corner_source"], "listing")
        self.assertEqual(report["result"]["decision"], "not_clean")
        self.assertEqual(report["result"]["scope"], "corners_only")
        self.assertNotIn("corner_messages", report["result"])
        self.assertEqual(report["jobs"], {"listing_whitening":"graded"})
        self.assertIsNone(report["request_text"])
        self.assertEqual(Path(report["result"]["assets"]["TL"]).read_bytes(), image(4))
        self.step()
        self.post.assert_called_once()
        self.sol.assert_called_once()
        self.api.perform.assert_not_called()

    def test_whole_back_duplicates_and_pairs_do_not_replace_singles(self):
        self.listing_images(1,2,3,4,5,6)
        self.ratings = [rating(q.CORNERS, "full"),rating(["TL"]),rating(["TL"]),
                        rating(["TR"]),rating(["BL","BR"]),rating(["BR"])]
        report = self.step()
        self.assertNotEqual(report["listing_quality"]["BL"], "clear")
        self.assertEqual(self.actions(), ["request"])
        self.sol.assert_not_called()

    def test_too_few_distinct_photos_no_extra_paid_check(self):
        self.listing_images(1,2,3,3,3)
        self.step()
        self.post.assert_not_called()
        self.assertEqual(self.actions(), ["request"])

    def test_rejected_listing_never_runs_extra_check(self):
        self.listing_images(1,2,3,4)
        self.first.return_value = {"decision":"not_clean"}
        self.assertEqual(self.step()["status"], "listing_rejected")
        self.post.assert_not_called()
        self.api.perform.assert_not_called()

    def test_listing_corner_check_error_holds_outreach(self):
        self.listing_images(1,2,3,4)
        self.post.side_effect = requests.Timeout()
        self.assertEqual(self.step()["status"], "corner_check_failed")
        self.step()
        self.post.assert_called_once()
        self.api.perform.assert_not_called()

    def test_wrong_receipt(self):
        self.step()
        self.msgs[0]["messageId"] = "unrelated"
        self.reply(1,2,3,4)
        self.step()
        self.get.assert_not_called()
        self.sol.assert_not_called()

    def test_existing_thread(self):
        self.api.has_conversation.return_value = True
        self.assertEqual(self.step()["status"], "request_existing_conversation")
        self.api.perform.assert_not_called()

    def test_ambiguous_send(self):
        self.api.perform.return_value = {}
        with self.assertRaises(ValueError):
            self.step()
        self.assertEqual(self.step()["status"], "request_sending")
        self.api.perform.assert_called_once()

    def test_invalid_quality(self):
        self.step()
        self.reply(1)
        self.ratings = [dict(rating(), TL="maybe")]
        with self.assertRaises(ValueError):
            self.step()
        self.assertEqual(self.actions(), ["request"])
        self.sol.assert_not_called()

    def test_unsafe_media(self):
        for url in ("http://i.ebayimg.com/a","https://i.ebayimg.com.bad.com/a","https://i.ebayimg.com@localhost/a"):
            with self.assertRaises(ValueError):
                q.fetch_attachment(dict(mediaType="IMAGE", mediaUrl=url), self.root)
        self.get.assert_not_called()

    def test_bad_sol(self):
        self.step()
        self.reply(1,2,3,4)
        self.ratings = [rating([c]) for c in q.CORNERS]
        self.sol.side_effect = ValueError("offline")
        self.assertEqual(self.step()["status"], "needs_review")
        self.assertEqual(self.actions(), ["request"])


    def test_centering_import(self):
        audit = self.root / "_audit"
        audit.mkdir()
        records = [dict(item_id=f"v1|{self.listing}|0", accepted=True, centering_gate=dict(accepted=True)),
                   dict(item_id="v1|111111111111|0", accepted=False)]
        (audit / "run.json").write_text(json.dumps(dict(
            settings=dict(pipeline="centering", source="ebay"), records=records)))
        self.assertEqual(list(pipeline.centering_passes(self.root)), [self.listing])

    def test_new_listing_photos(self):
        self.step()
        self.intent.return_value = "photos_added"
        self.reply(text="I added those pictures to the listing")
        self.assertIsNone(self.step()["result"])
        self.photos.assert_called_once()
        self.first.assert_called_once()
        self.sol.assert_not_called()
        self.assertEqual(self.actions(), ["request"])

    def test_phase_two_reject(self):
        self.step()
        self.reply(1,2,3,4)
        self.ratings = [rating([c]) for c in q.CORNERS]
        self.sol.return_value = dict(decision="not_clean", cost_usd=.03)
        self.assertEqual(self.step()["result"]["decision"], "not_clean")

    def test_nonstandard_promise(self):
        self.step()
        self.intent.return_value = "promise_photos"
        self.reply(text="I'll take photos in 3 days")
        self.assertIsNone(self.step()["due"])
        self.assertEqual(self.actions(), ["request"])

    def test_summary(self):
        pipeline.step(self.db, self.listing, self.client, self.root / self.listing)
        pipeline.write_summary(self.root)
        self.assertIn("request_pending", (self.root / "summary.csv").read_text(encoding="utf-8-sig"))

    def test_mismatched_messages(self):
        self.step()
        for field,value in [("conversationId","foreign"), ("recipientUsername","other"),
                            ("referenceId","234567890123"), ("createdDate","2025-01-01T01:00:00Z")]:
            self.reply(1)
            self.msgs[-1][field] = value
        self.step()
        self.get.assert_not_called()
        self.sol.assert_not_called()

    def test_mixed_attachments(self):
        self.step()
        self.reply(1,2,3,4,5,6)
        self.ratings = [rating(q.CORNERS, "full", "clear"), rating(kind="other")] + [
            rating([c]) for c in q.CORNERS]
        res = self.step()["result"]
        self.assertEqual(res["scope"], "corners_only")
        self.assertEqual(set(res["corner_messages"].values()), {"1"})
        import base64
        parts = self.sol.call_args.args[0]["messages"][1]["content"]
        actual = [base64.b64decode(part["image_url"]["url"].split(",")[1])
                  for part in parts if part["type"]=="image_url"]
        self.assertEqual(actual[8:], [image(i) for i in (3,4,5,6)])
        self.assertEqual([p["text"] for p in parts if p.get("text","").startswith("TARGET")],
                         ["TARGET view for " + c for c in q.CORNERS])

    def test_tampering(self):
        self.step()
        self.reply(1)
        self.ratings = [rating(["TL"])]
        row = self.step()
        Path(next(iter(row["reply_sources"].values()))["path"]).write_bytes(image(9))
        with self.assertRaisesRegex(ValueError,"identity"):
            self.step()
        self.sol.assert_not_called()

    def test_limit_pauses_other_items(self):
        import requests
        self.api.perform.side_effect = requests.HTTPError(response=Mock(status_code=429))
        with self.assertRaises(requests.HTTPError):
            self.step()
        self.listing = "111111111112"
        self.assertEqual(self.step()["send_pause"], "eBay HTTP 429")
        self.api.perform.assert_called_once()

    def test_reused_attachment_different_listing(self):
        self.step()
        self.reply(1)
        self.ratings = [rating(["TL"])]
        self.step()
        self.listing = "111111111112"
        self.api.perform.return_value = {"messageId":"request2"}
        self.api.conversations.return_value = dict(total=1, conversations=[
            dict(conversationId="b", referenceId=self.listing)])
        self.msgs[0]["messageId"] = "request2"
        self.step()
        with self.assertRaisesRegex(ValueError, "another listing"):
            self.step()
        self.sol.assert_not_called()

    def test_paged_attachments_out_of_order(self):
        self.step()
        self.reply(4,2)
        self.reply(1,3)
        self.api.conversation.side_effect = lambda thread,offset: dict(
            conversationId=thread,total=3,messages=list(reversed(self.msgs))[offset:offset+2])
        self.ratings = [rating([c]) for c in ("BR","TR","TL","BL")]
        result = self.step()["result"]
        self.assertEqual(result["corner_messages"],{"BR":"1","TR":"1","TL":"2","BL":"2"})
        for i,corner in enumerate(q.CORNERS,1):
            self.assertEqual(Path(result["assets"][corner]).read_bytes(),image(i))

    def test_stop_cancels_seller(self):
        self.step()
        self.reply(text="Stop messaging me")
        self.assertEqual(self.step()["status"], "closed")
        self.listing = "111111111112"
        self.assertEqual(self.step()["status"], "closed")
        self.api.perform.assert_called_once()

    def test_missing_back(self):
        self.packet.update(ready=False, reason="back_corner_sheet_unavailable")
        self.assertEqual(self.step()["status"], "no_viable_back")
        self.first.assert_not_called()
        self.api.perform.assert_not_called()

    def test_held_listing_no_outreach(self):
        for index, result in enumerate([
            dict(decision="not_clean"), dict(decision="needs_review"),
            dict(decision="clean",error="provider failure"),
            dict(decision="clean",stages=[dict(invalid=True,decision="clean")],
                 provenance=dict(requested_model="gpt-6-sol"))]):
            self.listing = str(400000000000 + index)
            self.first.return_value = result
            report = self.step()
            self.assertFalse(report["jobs"])
            self.assertIsNone(report["request_text"])
            self.assertEqual(self.step()["listing_result"], result)
        self.api.perform.assert_not_called()
        self.assertEqual(self.first.call_count, 4)

    def test_october_prompt_and_partial_download(self):
        # Exercise the actual listing classifier through the mock API transport.
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp)/"manifest.json"
            manifest.write_text(json.dumps(dict(photos=[dict(original_file="original.png"),
                                                         dict(status="download_failed")])))
            (Path(tmp)/"original.png").write_bytes(image(0))
            self.packet.update(manifest=str(manifest),context=str(Path(tmp)/"original.png"))
            self.photos.return_value = None
            self.photos.side_effect = self.real_photos
            self.patch("two_phase.prepare_back",return_value=self.packet)
            self.first.side_effect = self.real_sol
            self.step()
            body = self.sol.call_args.args[0]
            self.assertEqual(body["model"],"gpt-6-sol")
            self.assertEqual(body["messages"][0]["content"], pipeline.sol.SYSTEM)
            self.assertEqual(body["prompt_cache_options"], {"mode":"explicit"})
            self.assertEqual(self.actions(), ["request"])

    def test_repeated_listing_image_cannot_become_seller_evidence(self):
        self.step()
        self.reply(0)
        self.assertIsNone(self.step()["result"])
        self.post.assert_not_called()
        self.sol.assert_not_called()

    def test_previous_request_cannot_send(self):
        with self.db:
            self.db.execute("INSERT INTO cases VALUES(?,?,?,NULL)", (self.listing,"seller","awaiting_reply"))
            pipeline.enqueue(self.db,self.listing,"request",{"seller":"seller","text":"old"})
        with self.assertRaisesRegex(ValueError, "Legacy"):
            self.step()
        self.api.perform.assert_not_called()
