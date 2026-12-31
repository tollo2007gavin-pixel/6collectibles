"""Resolve seller promises relative to receipt. None holds ambiguous timing."""
import calendar
import re
from datetime import datetime, timedelta, timezone

NUMBERS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1,13)))
NUMBERS.update({"a":1,"an":1,"a couple of":2})
WEEKDAYS = [name.lower() for name in calendar.day_name]
DURATION = re.compile(r"\b(?:in|within|give me|wait|after)\s+(\d{1,3}|"+"|".join(sorted(NUMBERS,key=len,reverse=True))+r")\s+(minutes?|hours?|days?|weeks?)\b")
CLOCK = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\b")
DAY = re.compile(r"\b(day after tomorrow|tomorrow|today|tonight|"+"|".join(WEEKDAYS)+r")\b")
PERIOD = {"morning":12,"afternoon":18,"evening":24,"night":24,"tonight":24}


def promised_due(text, received):
    text = text.lower()
    # No seller location is available. Explicit US abbreviations use their stated offset.
    offsets={"utc":0,"gmt":0,"est":-5,"edt":-4,"cst":-6,"cdt":-5,"mst":-7,"mdt":-6,"pst":-8,"pdt":-7}
    zones=re.findall(r"\b("+"|".join(offsets)+r")\b",text)
    zone=timezone(timedelta(hours=offsets[zones[0]])) if zones else None
    now=datetime.fromtimestamp(received,zone)
    durations=list(DURATION.finditer(text))
    days=DAY.findall(text)
    clocks=CLOCK.findall(text)
    if len(durations)+bool(days or clocks)>1 or len(days)>1 or len(clocks)>1 or len(zones)>1:
        return None
    if durations:
        quantity,unit=durations[0].groups()
        n=int(quantity) if quantity.isdigit() else NUMBERS[quantity]
        return received+n*{"minute":60,"hour":3600,"day":86400,"week":604800}[unit.rstrip("s")] if n else None
    if re.search(r"\b(next week|weekend|month|january|february|march|april|may|june|july|august|september|october|november|december)\b|\d[/-]\d|\b(?:at|by|after)\s+\d",text) and not clocks:
        return None
    if re.search(r"\b(?:eastern|pacific|central|mountain|et|pt|ct|mt)\b",text) and not zones:
        return None
    if days or clocks:
        day=days[0] if days else "today"
        advance={"tomorrow":1,"day after tomorrow":2}.get(day,0)
        if day in WEEKDAYS:
            advance=(WEEKDAYS.index(day)-now.weekday())%7
            if not advance and "next "+day in text:
                advance=7
        minute=0
        if clocks:
            h,m,period=clocks[0]
            hour=int(h)%12+12*(period=="pm")
            minute=int(m or 0)
        else:
            hour=next((h for period,h in PERIOD.items() if period in text),24)
        target=now.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=advance,hours=hour,minutes=minute)
        if target.timestamp()<=received:
            if days:
                return None
            target+=timedelta(days=1)
        return target.timestamp()
    if re.search(r"\b(hours?|minutes?|weeks?|days?|noon|midnight)\b",text):
        return None
    return received+86400
