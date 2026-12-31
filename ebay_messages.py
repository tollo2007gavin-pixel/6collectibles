"""Send queued seller actions through the eBay Commerce Message API."""
from datetime import datetime, timezone
import os
import re
from urllib.parse import quote

import requests


class ListingUnavailable(ValueError):
    """The latest Browse response does not support contacting this seller."""


def available_listing(client, listing, expected_seller):
    """Fetch fresh details for the exact item immediately before authorizing a message."""
    item = f"v1|{listing}|0"
    try:
        detail = client.details(item)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (404, 410):
            raise ListingUnavailable("Listing no longer available") from exc
        raise
    seller = (detail.get("seller") or {}).get("username")
    if (detail.get("itemId") != item or not seller or not expected_seller
            or seller.casefold() != expected_seller.casefold()):
        raise ListingUnavailable("Listing or seller changed")
    now = datetime.now(timezone.utc)
    for key in ("itemStartDate", "itemEndDate"):
        if key not in detail:
            continue
        try:
            when = datetime.fromisoformat(detail[key].replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ListingUnavailable("Invalid listing date") from exc
        if when.tzinfo is None or (when > now if key == "itemStartDate" else when <= now):
            raise ListingUnavailable("Listing is not active")
    for entry in detail.get("estimatedAvailabilities") or []:
        if not isinstance(entry, dict) or entry.get("estimatedAvailabilityStatus") not in ("IN_STOCK", "LIMITED_STOCK"):
            continue
        quantity = entry.get("estimatedAvailableQuantity", 1)
        if type(quantity) is int and quantity > 0:
            return detail
    raise ListingUnavailable("eBay did not confirm available stock")


class EbayMessages:
    @classmethod
    def configured(cls, environment):
        host = cls.host(environment)
        prefix = "EBAY_" + environment.upper() + "_"
        refresh = os.getenv(prefix+"MESSAGE_REFRESH_TOKEN")
        if refresh:
            client_id = os.getenv(prefix+"CLIENT_ID") or os.getenv("EBAY_CLIENT_ID")
            client_secret = os.getenv(prefix+"CLIENT_SECRET") or os.getenv("EBAY_CLIENT_SECRET")
            if not client_id or not client_secret:
                raise ValueError("Set the app credentials that issued the messaging refresh token")
            response = requests.post(host+"/identity/v1/oauth2/token",
                auth=(client_id,client_secret),
                data={"grant_type":"refresh_token","refresh_token":refresh,
                      "scope":"https://api.ebay.com/oauth/api_scope/commerce.message"},timeout=30)
            response.raise_for_status()
            return cls(response.json()["access_token"], environment)
        token = os.getenv(prefix+"MESSAGE_USER_TOKEN")
        if environment=="production" and not token:
            token=os.getenv("EBAY_MESSAGE_USER_TOKEN")
        return cls(token, environment)

    @staticmethod
    def host(environment):
        return {"sandbox":"https://api.sandbox.ebay.com","production":"https://api.ebay.com"}[environment]

    def __init__(self, user_token, environment):
        if not user_token:
            raise ValueError("An eBay user token with commerce.message scope is required")
        self.http = requests.Session()
        self.http.headers["Authorization"] = "Bearer " + user_token
        self.base = self.host(environment)+"/commerce/message/v1"

    def conversations(self, offset, **filters):
        response = self.http.get(self.base+"/conversation",
            params={"conversation_type":"FROM_MEMBERS","offset":offset,"limit":10,**filters},timeout=30)
        response.raise_for_status()
        return response.json()

    def has_conversation(self, **filters):
        response = self.http.get(self.base+"/conversation",
            params=dict(conversation_type="FROM_MEMBERS", limit=1, **filters), timeout=30)
        response.raise_for_status()
        page = response.json()
        total = page.get("total")
        if type(total) is not int or total < 0:
            raise ValueError("eBay did not confirm the conversation lookup")
        return total > 0 or bool(page.get("conversations"))

    def conversation(self, thread, offset=0):
        response = self.http.get(self.base+"/conversation/"+quote(thread,safe=""),
                                 params={"conversation_type":"FROM_MEMBERS","offset":offset,"limit":50},timeout=30)
        response.raise_for_status()
        return response.json()

    def perform(self, listing, kind, payload):
        if kind == "clarification":
            endpoint = "/send_message"
            body = {"conversationId":payload["thread"],"messageText":payload["text"]}
        elif kind == "request":
            item = re.fullmatch(r"(?:v1\|)?(\d+)(?:\|\d+)?",listing)
            if not item:
                raise ValueError("Expected eBay listing ID")
            endpoint = "/send_message"
            body = {"otherPartyUsername":payload["seller"],"messageText":payload["text"],
                    "reference":{"referenceType":"LISTING","referenceId":item[1]}}
        else:
            raise ValueError("Unsupported eBay action")
        response = self.http.post(self.base+endpoint,json=body,timeout=30)
        response.raise_for_status()
        return response.json() if response.content else {}
