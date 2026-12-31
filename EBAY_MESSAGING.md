# Test eBay seller messaging

Open **Actions → Test eBay seller messaging → Run workflow**.

1. Choose **screen** to look at real listings. Check the run summary for listing IDs and gate results. The outline comes from the existing back photo detector. The score is the largest share of near-white pixels among the border regions. The test holds scores above 0.003 and flags scores of at least 0.08 as possible obvious whitening. A pass still needs a visual review of the listing photos.
2. Choose **check** to verify that the Production user token can read conversations. The summary reports whether eBay accepted the request.
3. To test one actual message, choose **send**, enter the 12-digit listing number, and confirm the listing needs sharper back corner photos. The job reruns the gate, checks for an existing conversation, and asks the seller for all four corners. The summary records eBay's receipt if available. A run that loses its receipt retains the send reservation. Check eBay Sent Messages for the outcome.

For a card and seller you selected yourself, **direct** tests the Message API independently of listing search and whitening. Enter the listing number and the exact eBay username from the listing, and confirm it needs sharper photos. Both send modes recheck the listing ID, seller, listing dates and current stock through Browse before reserving the send. If eBay cannot confirm availability, no message is sent.

The pilot relies on your photo review. Skip the request if there is already one clear close-up of each back corner. The [two-phase worker](TWO_PHASE.md) automates that check. The pilot covers the initial photo request only.

For GitHub, add a fresh Production OAuth user token with the `commerce.message` permission in **Settings → Secrets and variables → Actions** as `EBAY_PRODUCTION_MESSAGE_USER_TOKEN`. For repeated tests, you can use `EBAY_PRODUCTION_MESSAGE_REFRESH_TOKEN` with the corresponding Production app credentials. Set `EBAY_PRODUCTION_CLIENT_ID` and `EBAY_PRODUCTION_CLIENT_SECRET` if that app is different from the one used for the existing `EBAY_CLIENT_ID` and `EBAY_CLIENT_SECRET` listing secrets.

For a local check, copy `.env.example` to `.env` and fill in the same token there. Run `python seller_message_pilot.py check`. Git ignores the local `.env` file.
