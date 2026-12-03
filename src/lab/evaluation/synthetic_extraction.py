"""Synthetic structured-extraction items with exact gold labels (contamination-free by construction).

Four record types x two phrasing templates. Field values are drawn with a seeded RNG and rendered
into natural text (dates as "March 4, 2026", times as "3:30 PM", money as "$1,250.00"). The gold
is the normalized value (ISO date, 24h time, number), so the model must both find and normalize.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

SPECS: dict[str, dict[str, str]] = {
    "invoice": {"vendor": "string", "invoice_number": "string", "date": "date", "total_amount": "number", "currency": "string"},
    "meeting": {"title": "string", "date": "date", "start_time": "time", "location": "string", "attendees": "list"},
    "task": {"task": "string", "due_date": "date", "priority": "string", "assignee": "string"},
    "shipping": {"tracking_number": "string", "carrier": "string", "origin_city": "string",
                 "destination_city": "string", "ship_date": "date", "weight_kg": "number"},
}

FIELD_HELP = {
    "date": "date in YYYY-MM-DD format", "time": "24-hour time in HH:MM format", "number": "a number (no units or currency symbols)",
    "list": "a list of strings", "string": "a string",
}

VENDORS = ["Northwind Traders", "Blue Harbor Supplies", "Kestrel Analytics", "Maple Ridge Printing", "Orion Office Goods",
           "Silverline Logistics", "Juniper Software", "Redwood Catering"]
CURRENCIES = [("USD", "$"), ("EUR", "€"), ("GBP", "£")]
TITLES = ["quarterly budget review", "product roadmap sync", "hiring committee", "security incident retrospective",
          "customer onboarding kickoff", "research reading group"]
ROOMS = ["Room 4B", "the Atlas conference room", "Building 2, Floor 3", "the library annex", "Lab 117"]
PEOPLE = ["Amina Yusuf", "Daniel Okafor", "Priya Raman", "Lukas Becker", "Sofia Marquez", "Hiro Tanaka", "Grace Liu",
          "Omar Haddad", "Elena Petrova", "Noah Williams"]
TASKS = ["update the onboarding guide", "renew the SSL certificates", "draft the grant report", "migrate the test server",
         "review the vendor contract", "prepare the board slides", "audit the expense claims"]
PRIORITIES = ["high", "medium", "low"]
CARRIERS = ["DHL", "FedEx", "UPS", "Royal Mail", "Aramex"]
CITIES = ["Lahore", "Rotterdam", "Nairobi", "Montreal", "Osaka", "Lisbon", "Denver", "Istanbul"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def _date(rng: random.Random) -> date:
    return date(2026, 1, 1) + timedelta(days=rng.randrange(365))


def _say_date(d: date, style: int) -> str:
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}" if style == 0 else f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def _time(rng: random.Random) -> tuple[str, str]:
    h, m = rng.randrange(8, 18), rng.choice([0, 15, 30, 45])
    spoken = f"{(h - 1) % 12 + 1}:{m:02d} {'AM' if h < 12 else 'PM'}"
    return spoken, f"{h:02d}:{m:02d}"


def make_record(kind: str, template: int, rng: random.Random) -> tuple[str, dict[str, Any]]:
    if kind == "invoice":
        cur, sym = rng.choice(CURRENCIES)
        amount = round(rng.uniform(80, 9000), 2)
        g = {"vendor": rng.choice(VENDORS), "invoice_number": f"INV-{rng.randrange(10000, 99999)}",
             "date": _date(rng), "total_amount": amount, "currency": cur}
        money = f"{sym}{amount:,.2f}"
        text = (f"Hi team, please find attached invoice {g['invoice_number']} from {g['vendor']}, dated "
                f"{_say_date(g['date'], 0)}. The total due is {money}. Payment terms are net 30."
                if template == 0 else
                f"{g['vendor']} billed us {money} on {_say_date(g['date'], 1)} (reference {g['invoice_number']}). "
                f"Can someone in finance approve it this week?")
    elif kind == "meeting":
        spoken, hhmm = _time(rng)
        people = rng.sample(PEOPLE, rng.randint(2, 4))
        g = {"title": rng.choice(TITLES), "date": _date(rng), "start_time": hhmm, "location": rng.choice(ROOMS),
             "attendees": people}
        names = ", ".join(people[:-1]) + f" and {people[-1]}"
        text = (f"Calendar invite: the {g['title']} is scheduled for {_say_date(g['date'], 0)} at {spoken} in "
                f"{g['location']}. Invited: {names}."
                if template == 0 else
                f"Quick note: {names} will meet in {g['location']} on {_say_date(g['date'], 1)}, starting {spoken}, "
                f"for the {g['title']}.")
    elif kind == "task":
        g = {"task": rng.choice(TASKS), "due_date": _date(rng), "priority": rng.choice(PRIORITIES),
             "assignee": rng.choice(PEOPLE)}
        text = (f"New ticket assigned to {g['assignee']}: {g['task']}. Priority: {g['priority']}. "
                f"Due {_say_date(g['due_date'], 0)}."
                if template == 0 else
                f"Can {g['assignee']} {g['task']} by {_say_date(g['due_date'], 1)}? "
                f"I'd call it {g['priority']} priority.")
    elif kind == "shipping":
        a, b = rng.sample(CITIES, 2)
        g = {"tracking_number": f"{rng.choice('ABCDEFGHJK')}{rng.randrange(10**9, 10**10)}", "carrier": rng.choice(CARRIERS),
             "origin_city": a, "destination_city": b, "ship_date": _date(rng), "weight_kg": round(rng.uniform(0.5, 40), 1)}
        text = (f"Your parcel left {a} on {_say_date(g['ship_date'], 0)} with {g['carrier']} and is on its way to "
                f"{b}. Tracking number: {g['tracking_number']}. Weight: {g['weight_kg']} kg."
                if template == 0 else
                f"Shipment {g['tracking_number']} ({g['weight_kg']} kg) was handed to {g['carrier']} on "
                f"{_say_date(g['ship_date'], 1)}. Route: {a} to {b}.")
    else:
        raise ValueError(kind)
    gold = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in g.items()}
    return text, gold


# Field-specific instructions where the type alone is ambiguous. Added after the M2 dev spot-check:
# "a string" let the model answer "$" for the currency, which is a defensible reading, so the gold
# ("USD") was unfair until the prompt asked for the ISO code.
FIELD_OVERRIDES = {"currency": "3-letter ISO currency code (e.g. USD, EUR, GBP)"}


def build_prompt(kind: str, text: str) -> str:
    fields = "\n".join(f'- "{k}": {FIELD_OVERRIDES.get(k, FIELD_HELP[t])}' for k, t in SPECS[kind].items())
    return (f"Extract the following fields from the text and return them as a JSON object with exactly these keys:\n"
            f"{fields}\nUse null for a field that is not in the text. Return only the JSON object.\n\nText: {text}")


def generate(n_per_kind: int = 10, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items = []
    for kind in SPECS:
        for i in range(n_per_kind):
            template = i % 2
            text, gold = make_record(kind, template, rng)
            items.append({"source_id": f"{kind}-{i:02d}", "kind": kind, "template": template,
                          "prompt": build_prompt(kind, text), "gold": {"fields": gold, "spec": SPECS[kind]}})
    return items
