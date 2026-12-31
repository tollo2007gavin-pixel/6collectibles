# October Sol screening and seller corner requests

The local worker accepts selected 12-digit eBay listing numbers or the folder from an eBay centering-only run. It processes active near-mint, ungraded listings. The existing GitHub card runner remains separate.

## Listing inspection

When the back detector can locate a complete rear photo and prepare its sheet and tips, the worker sends that card to October Sol. It uses gpt-6-sol with high reasoning, eight reference cards and one uncached request per listing. No visibility score, minimum sharpness test or Luna prescreen applies. An unrelated failed image download does not block a valid back.

- **Clean** queues one concise request for sharp close-ups of all four back corners. The worker saves the wording for that listing.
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

The worker reuses saved verdicts and drafts on restart. It checks for existing conversations on the listing, honors seller opt-outs and avoids repeating unconfirmed sends. Earlier cases from other workflows are held separately. After an HTTP rejection during dispatch, check the eBay response and Sent Messages. Use --resume-sends with --send only after resolving the problem. This clears the queue-wide pause. It does not retry an uncertain send.

## Seller confirmation

Replies must match the original request receipt, conversation, listing, seller and buyer. A promise gets one reminder after 24 hours unless the seller specifies another time. A refusal ends outreach.

Only eBay-hosted images attached to the seller's replies can supply corner evidence. The worker ignores listing updates, exact copies of downloaded listing photos, fronts and full-card views. Luna identifies clear back corners across replies. Sol inspects the selected close-ups together after all four corners are covered. The confirmation covers the corners only. Identity checks cannot prove the seller photographed the same physical copy.

See **outputs/two_phase/summary.csv** for the two verdicts and **outputs/two_phase/ITEM_NUMBER/report.json** for evidence, decisions, source message IDs and pending requests. Treat the queue, seller photos and reports as private. Use one account and one worker per queue. Keep the machine awake during monitoring. Ctrl+C stops the worker. Re-run with the same listings to resume.
