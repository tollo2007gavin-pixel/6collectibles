# October Sol screening and seller corner requests

The local worker accepts selected 12-digit eBay listing numbers or the folder from an eBay centering-only run. It processes active near-mint, ungraded listings. The existing GitHub card runner remains separate.

## Listing inspection

When the back detector can locate a complete rear photo and prepare its sheet and tips, the worker sends that card to October Sol. It uses gpt-6-sol with high reasoning, eight reference cards and one uncached request per listing. No visibility score, minimum sharpness test or Luna prescreen applies. An unrelated failed image download does not block a valid back.

- **Clean** normally queues one request for sharp close-ups of all four back corners. The worker saves the wording for that listing.
- When the listing has at least four distinct original photos besides the selected full back, Luna checks those other photos in groups of up to four. This incurs additional vision charges even in preview mode. A separate sharp back close-up for each of the four corners goes straight to the final Sol corner check. No seller request is created. Full-card images, photos with two clear corners, repeated views of the same corner and exact duplicates cannot complete the set. An incomplete set still needs photos. A failed vision check holds outreach for review.
- **Not clean** stops outreach for that listing.
- **Needs review**, invalid responses, missing backs and interrupted inspections do not authorize messages.

A clean listing verdict is preliminary. It means no visible whitening was identified in the available evidence.

## Run locally

Use the dependencies in requirements_runner.txt and a private settings file containing EBAY_CLIENT_ID, EBAY_CLIENT_SECRET and OPENAI_API_KEY. Replace the sample number or folder below.

These commands make paid vision calls and preview eligible requests without sending them.

```powershell
python two_phase.py 123456789012 --env-file "$HOME\6collectibles\.env"
python two_phase.py --from-run "outputs/card_runs/YOUR_RUN" --env-file "$HOME\6collectibles\.env"
```

**Live seller contact** requires the production messaging credentials described in [eBay messaging](EBAY_MESSAGING.md). Add --send to dispatch and --watch to keep checking for replies every five minutes. For example, the following command can send real messages.

```powershell
python two_phase.py 123456789012 --send --watch --env-file "$HOME\6collectibles\.env"
```

The worker reuses saved verdicts and drafts on restart. It checks for existing conversations on the listing, honors seller opt-outs and avoids repeating unconfirmed sends. Before each request or requested clarification it fetches current eBay details and checks the item, seller, condition, listing dates and stock. Missing or negative stock evidence, ended listings, and identity or condition changes block the send. If the photo URLs changed, or a legacy draft lacks the photo check, the case is held as photos_need_review. Review these holds manually. Earlier cases from other workflows are held separately. After an HTTP rejection during dispatch, check the eBay response and Sent Messages. Use --resume-sends with --send only after resolving the problem. This clears the queue-wide pause. It does not retry an uncertain send.

## Seller confirmation

Replies must match the original request receipt, conversation, listing, seller and buyer. Silence and promises never trigger reminders. Starting the updated worker cancels old pending reminder and archive jobs and clears due dates. Monitoring can still collect later replies. A seller who asks which photos are needed can receive a clarification when sending is enabled. A refusal ends outreach.

After a request, only eBay-hosted images attached to the seller's replies can supply corner evidence. The worker ignores listing updates, exact copies of downloaded listing photos, fronts and full-card views. Luna identifies clear back corners across replies. Sol inspects the selected close-ups together after all four corners are covered. The report distinguishes listing photos from seller replies and never mixes the two sources. The confirmation covers the corners only. Identity checks cannot prove the seller photographed the same physical copy.

See **outputs/two_phase/summary.csv** for the two verdicts and **outputs/two_phase/ITEM_NUMBER/report.json** for evidence, decisions, source message IDs and pending requests. Treat the queue, seller photos and reports as private. Use one account and one worker per queue. Keep the machine awake during monitoring. Ctrl+C stops the worker. Re-run with the same listings to resume.
