"""Generate the synthetic labelled transactions for the classifier exercise.

Every transaction is fictional. Brands are public NZ businesses; person names
are made up. The label is fixed when a transaction is generated, so no row is
labelled by hand.

Each transaction is written two ways:

- `csv_description` goes through the assessor's real CSV path
  (`extract_normalize._csv_description`), so it is exactly what the app
  builds from a bank CSV export: `TFR TO J SMITH`, `AA INSURANCE DIRECT DEBIT`.
- `pdf_description` is what a text PDF statement prints for the same
  payment, in one of four bank styles: card masks, times, branch names,
  reference numbers and the bank's own words for each payment type.

A fifth bank (Kiwibank) is not used, so it can serve as an unseen layout
later.

Merchants are split into a seen group (A) and an unseen group (B) per
category. Train and val hold group A only, in CSV wording. Dev and test hold
new transactions from both groups, in both wordings, so a CSV-vs-PDF gap can
only come from the wording.

Usage:  python classifier/data/generate.py
"""

from __future__ import annotations

import csv
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "assessor"))
sys.path.insert(0, str(ROOT))

from extract_normalize import _csv_description  # noqa: E402  (the app's real CSV wording)

from classifier.categories import CATEGORIES  # noqa: E402

OUT = Path(__file__).resolve().parent
SEED = 42
START = date(2026, 4, 1)
DAYS = 91  # three statement months
SIZES = {"train": 1800, "val": 200, "dev": 400, "test": 400}
UNSEEN_SHARE = 0.5  # share of dev/test rows from merchants never trained on

# category -> list of (payee name, payment kinds, (min $, max $))
# kinds: card purchase, dd direct debit, ap automatic payment,
#        bp bill payment, tfr transfer
MERCHANTS: dict[str, list[tuple[str, tuple[str, ...], tuple[float, float]]]] = {
    "food_grocery_clothing_personal_care": [
        ("PAK N SAVE", ("card",), (40, 320)),
        ("COUNTDOWN", ("card",), (20, 260)),
        ("NEW WORLD", ("card",), (20, 240)),
        ("FOUR SQUARE", ("card",), (8, 60)),
        ("FRESH CHOICE", ("card",), (15, 140)),
        ("FARRO FRESH", ("card",), (25, 180)),
        ("THE WAREHOUSE", ("card",), (15, 200)),
        ("KMART", ("card",), (15, 180)),
        ("FARMERS", ("card",), (30, 250)),
        ("UNICHEM PHARMACY STORE", ("card",), (8, 70)),
        ("HALLENSTEINS", ("card",), (40, 220)),
        ("BIN INN", ("card",), (10, 90)),
    ],
    "transport": [
        ("Z ENERGY", ("card",), (40, 130)),
        ("BP CONNECT", ("card",), (40, 140)),
        ("MOBIL", ("card",), (35, 120)),
        ("GULL", ("card",), (35, 120)),
        ("CALTEX", ("card",), (35, 130)),
        ("AT HOP TOP UP", ("card",), (20, 60)),
        ("WILSON PARKING", ("card",), (5, 30)),
        ("UBER TRIP", ("card",), (12, 55)),
        ("NZTA VEHICLE LICENCE", ("bp",), (40, 110)),
        ("MIDAS CAR SERVICE", ("card",), (90, 450)),
        ("WAKA KOTAHI ROAD TOLL", ("bp",), (3, 20)),
    ],
    "utilities": [
        ("MERIDIAN ENERGY", ("dd",), (120, 320)),
        ("CONTACT ENERGY", ("dd",), (110, 300)),
        ("GENESIS ENERGY", ("dd",), (110, 290)),
        ("MERCURY NZ", ("dd",), (100, 280)),
        ("WATERCARE SERVICES", ("bp", "dd"), (60, 190)),
        ("SPARK NZ", ("dd",), (70, 140)),
        ("ONE NZ", ("dd",), (60, 130)),
        ("2DEGREES", ("dd",), (40, 110)),
        ("ELECTRIC KIWI", ("dd",), (90, 260)),
        ("AUCKLAND COUNCIL RATES", ("bp", "dd"), (250, 900)),
        ("ROCKGAS", ("bp",), (60, 160)),
    ],
    "insurance": [
        ("AA INSURANCE", ("dd",), (60, 240)),
        ("AMI INSURANCE", ("dd",), (60, 220)),
        ("STATE INSURANCE", ("dd",), (60, 230)),
        ("TOWER INSURANCE", ("dd",), (55, 210)),
        ("SOUTHERN CROSS HEALTH", ("dd",), (80, 260)),
        ("NIB NZ", ("dd",), (70, 220)),
        ("PARTNERS LIFE", ("dd",), (40, 160)),
        ("AIA LIFE", ("dd",), (40, 170)),
        ("FIDELITY LIFE", ("dd",), (40, 150)),
        ("COVE INSURANCE", ("dd",), (20, 60)),
    ],
    "recreation_entertainment": [
        ("EVENT CINEMAS", ("card",), (15, 70)),
        ("HOYTS", ("card",), (15, 60)),
        ("TICKETMASTER", ("card",), (60, 280)),
        ("TIMEZONE", ("card",), (20, 80)),
        ("BURGER KING", ("card",), (10, 45)),
        ("MCDONALDS", ("card",), (8, 40)),
        ("HELLS PIZZA", ("card",), (25, 70)),
        ("DOMINOS PIZZA", ("card",), (15, 55)),
        ("THE COFFEE CLUB", ("card",), (6, 40)),
        ("SKYCITY ENTERTAINMENT", ("card",), (30, 200)),
        ("JB HI FI", ("card",), (30, 300)),
    ],
    "monthly_subscriptions": [
        ("NETFLIX.COM", ("card",), (16, 30)),
        ("SPOTIFY", ("card",), (14, 25)),
        ("DISNEY PLUS", ("card",), (12, 20)),
        ("NEON TV", ("card",), (16, 25)),
        ("SKY TV", ("dd",), (40, 120)),
        ("APPLE.COM BILL", ("card",), (2, 30)),
        ("GOOGLE STORAGE", ("card",), (3, 15)),
        ("YOUTUBE PREMIUM", ("card",), (15, 25)),
        ("CITY FITNESS", ("dd",), (25, 40)),
        ("LES MILLS", ("dd",), (25, 45)),
        ("AMAZON PRIME", ("card",), (8, 15)),
    ],
    "education": [
        ("AUCKLAND GRAMMAR SCHOOL", ("bp",), (100, 900)),
        ("ROSEHILL COLLEGE", ("bp",), (80, 600)),
        ("MT ROSKILL PRIMARY", ("bp",), (40, 300)),
        ("UNIVERSITY OF AUCKLAND", ("bp",), (300, 2500)),
        ("AUT UNIVERSITY", ("bp",), (300, 2200)),
        ("MASSEY UNIVERSITY", ("bp",), (300, 2100)),
        ("WHITCOULLS", ("card",), (15, 120)),
        ("KUMON EDUCATION", ("ap",), (120, 220)),
        ("STUDYLINK", ("bp",), (50, 400)),
        ("ACG PARNELL COLLEGE", ("bp",), (500, 4000)),
    ],
    "childcare_child_support": [
        ("BEST START", ("ap",), (150, 600)),
        ("KINDERCARE LEARNING", ("ap",), (150, 650)),
        ("BARNARDOS", ("ap",), (100, 450)),
        ("KIDICORP", ("ap",), (120, 500)),
        ("LITTLE WONDERS", ("ap",), (120, 480)),
        ("PORSE IN HOME", ("ap",), (100, 420)),
        ("IRD CHILD SUPPORT", ("dd", "ap"), (150, 700)),
        ("KIDS CLUB OSCAR", ("bp",), (40, 200)),
        ("ABC LEARNING", ("ap",), (150, 520)),
        ("PLAYCENTRE AOTEAROA", ("bp",), (20, 120)),
    ],
    "rent_board_paid": [
        ("BARFOOT THOMPSON RENTALS", ("ap",), (500, 900)),
        ("QUINOVIC PROPERTY", ("ap",), (480, 880)),
        ("HARCOURTS RENTAL", ("ap",), (450, 850)),
        ("RAY WHITE RENTALS", ("ap",), (450, 860)),
        ("CRESCENT PROPERTY MGMT", ("ap",), (500, 950)),
        ("KAINGA ORA RENT", ("dd", "ap"), (150, 450)),
        ("LUGTONS PROPERTY", ("ap",), (430, 780)),
        ("TOMMYS RENTALS", ("ap",), (500, 900)),
        ("RENT M HOHAIA", ("ap", "tfr"), (250, 600)),
        ("BOARD T NGATA", ("ap", "tfr"), (150, 350)),
    ],
    "medical": [
        ("COUNTIES MEDICAL", ("card",), (19, 80)),
        ("WHITE CROSS", ("card",), (40, 120)),
        ("LIFE PHARMACY", ("card",), (8, 70)),
        ("CHEMIST WAREHOUSE", ("card",), (8, 90)),
        ("SPECSAVERS", ("card",), (60, 400)),
        ("LUMINO THE DENTISTS", ("card",), (90, 600)),
        ("AUCKLAND RADIOLOGY", ("card",), (50, 300)),
        ("UNICHEM PHARMACY DISPENSARY", ("card",), (5, 30)),
        ("PHYSIO MOVE", ("card",), (60, 110)),
        ("TOTAL HEALTHCARE MEDICAL", ("card",), (19, 75)),
    ],
    "extracurricular": [
        ("ROYAL SCHOOL OF BALLET", ("bp", "ap"), (60, 220)),
        ("JUNIOR RUGBY CLUB", ("bp",), (40, 180)),
        ("SWIMMING POOL LESSONS", ("card",), (15, 90)),
        ("AQUAGYM ACADEMY", ("ap",), (60, 160)),
        ("YAMAHA MUSIC SCHOOL", ("ap",), (80, 220)),
        ("CODE CLUB NZ", ("bp",), (50, 200)),
        ("NETBALL NORTH HARBOUR", ("bp",), (40, 160)),
        ("SCOUTS AOTEAROA", ("bp",), (40, 140)),
        ("KARATE DOJO", ("ap",), (40, 120)),
        ("ART ATTACK STUDIO", ("card",), (30, 120)),
    ],
    "kiwisaver_savings_investments": [
        ("KIWISAVER IRD", ("dd",), (50, 300)),
        ("SIMPLICITY KIWISAVER", ("ap",), (50, 300)),
        ("MILFORD ASSET MGMT", ("ap",), (100, 600)),
        ("SHARESIES", ("card", "ap"), (20, 500)),
        ("HATCH INVEST", ("ap",), (50, 600)),
        ("INVESTNOW", ("ap",), (100, 800)),
        ("KERNEL WEALTH", ("ap",), (50, 500)),
        ("BOOSTER SAVINGS", ("ap",), (50, 400)),
        ("SUPERLIFE", ("ap",), (50, 400)),
        ("GENERATE KIWISAVER", ("dd",), (50, 300)),
    ],
    "donations_tithings": [
        ("RED CROSS NZ", ("ap",), (10, 60)),
        ("SPCA AUCKLAND", ("ap",), (10, 50)),
        ("WORLD VISION NZ", ("ap",), (40, 80)),
        ("CITY HOPE CHURCH", ("ap",), (50, 400)),
        ("STARSHIP FOUNDATION", ("ap",), (15, 100)),
        ("CANCER SOCIETY", ("ap",), (10, 60)),
        ("SALVATION ARMY", ("ap",), (10, 80)),
        ("UNICEF NZ", ("ap",), (20, 60)),
        ("ST PATRICKS PARISH", ("ap",), (20, 200)),
        ("GREENPEACE NZ", ("ap",), (15, 50)),
    ],
    "internal_transfer": [
        ("J SMITH", ("tfr",), (50, 2500)),
        ("JANE SMITH", ("tfr",), (50, 2000)),
        ("SMITH J & K", ("tfr",), (100, 3000)),
        ("SAVINGS", ("tfr",), (50, 1500)),
        ("BILLS ACCOUNT", ("tfr",), (100, 1800)),
        ("HOLIDAY FUND", ("tfr",), (20, 600)),
        ("ONLINE CALL ACCT", ("tfr",), (50, 2000)),
        ("RAINY DAY", ("tfr",), (20, 500)),
        ("K SMITH", ("tfr",), (50, 1500)),
        ("JOINT ACCOUNT", ("tfr",), (100, 2500)),
    ],
    "credit_card_repayment": [
        ("VISA 4567", ("tfr", "bp"), (200, 2500)),
        ("ANZ VISA", ("bp", "tfr"), (200, 2500)),
        ("ASB VISA", ("bp", "tfr"), (200, 2400)),
        ("BNZ MASTERCARD", ("bp", "tfr"), (150, 2200)),
        ("WESTPAC MASTERCARD", ("bp", "tfr"), (150, 2300)),
        ("AMEX NZ", ("bp",), (100, 2000)),
        ("Q CARD", ("dd", "bp"), (50, 500)),
        ("GEM VISA", ("dd", "bp"), (50, 600)),
        ("FARMERS MASTERCARD", ("dd", "bp"), (40, 400)),
        ("KIWIBANK CREDIT CARD", ("bp", "tfr"), (150, 1800)),
    ],
    "loan_repayment": [
        ("HARMONEY", ("dd",), (150, 600)),
        ("FINANCE NOW", ("dd",), (120, 500)),
        ("UDC FINANCE", ("dd", "ap"), (200, 700)),
        ("MTF FINANCE", ("dd", "ap"), (150, 650)),
        ("AVANTI FINANCE", ("dd",), (150, 600)),
        ("LATITUDE FINANCIAL", ("dd",), (100, 500)),
        ("NZCU PERSONAL LOAN", ("ap",), (120, 450)),
        ("SQUIRREL PEER LOAN", ("dd",), (150, 550)),
        ("TURNERS CAR LOAN", ("dd", "ap"), (180, 650)),
        ("BASALT FINANCE", ("dd",), (100, 400)),
    ],
    "mortgage_repayment": [
        ("ANZ HOME LOAN", ("ap", "dd"), (900, 3200)),
        ("ASB HOME LOAN", ("ap", "dd"), (900, 3100)),
        ("BNZ HOME LOAN", ("ap", "dd"), (900, 3000)),
        ("WESTPAC MORTGAGE", ("ap", "dd"), (900, 3300)),
        ("KIWIBANK MORTGAGE", ("ap", "dd"), (850, 2900)),
        ("SBS BANK MORTGAGE", ("ap", "dd"), (800, 2600)),
        ("TSB HOME LOAN", ("ap", "dd"), (800, 2500)),
        ("CO-OPERATIVE BANK LOAN", ("ap", "dd"), (800, 2400)),
        ("RESIMAC HOME LOAN", ("dd",), (900, 3000)),
        ("PEPPER MONEY MORTGAGE", ("dd",), (900, 2900)),
    ],
}

# How a bank CSV export labels each payment kind. `_csv_description` turns
# these into its own vocabulary; a card purchase keeps the bare payee.
CSV_TYPE = {"card": "EFTPOS", "dd": "DD", "ap": "AP", "bp": "BP", "tfr": "TFR"}

BANKS = ("ANZ", "ASB", "BNZ", "WESTPAC")
BRANCHES = (
    "ALBANY", "NEWMARKET", "SYLVIA PARK", "WAIRAU ROAD", "PONSONBY",
    "HENDERSON", "MANUKAU", "TAKAPUNA", "BOTANY", "MT EDEN",
)
MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def _acct(rng: random.Random) -> str:
    return f"{rng.randint(1, 38):02d}-{rng.randint(0, 9999):04d}-{rng.randint(0, 9999999):07d}-{rng.randint(0, 99):02d}"


def _ref(rng: random.Random) -> str:
    return str(rng.randint(100000, 99999999))


# Real-statement patterns recorded in assessor/extract_normalize.py (the rules
# the extractor needed for real PDFs). Only the patterns are reused here.
REALISTIC = True

# One payee printed in different forms on different rows, as with
# "MISS Y ZHANG a" / "Bill Payment ZHANG RUOYU" in the extractor's notes.
PERSON_FORMS = {
    "J SMITH": ("MISS J SMITH a", "SMITH JANE", "J SMITH", "JANE SMITH"),
    "JANE SMITH": ("MISS JANE SMITH", "SMITH J", "J SMITH a"),
    "K SMITH": ("MR K SMITH a", "SMITH KEVIN", "K SMITH"),
    "SMITH J & K": ("SMITH J AND K", "J & K SMITH", "SMITH JK"),
    "RENT M HOHAIA": ("M HOHAIA", "HOHAIA MERE", "MRS M HOHAIA a"),
    "BOARD T NGATA": ("T NGATA", "NGATA TAMATI", "MR T NGATA a"),
}
# Descriptor drift: a brand that statements print under another name
# (the extractor collapses WOOLWORTHS and COUNTDOWN onto one key).
BRAND_FORMS = {
    "COUNTDOWN": ("WOOLWORTHS NZ", "COUNTDOWN", "WOOLWORTHS"),
}


def _pdf_name(name: str, rng: random.Random) -> str:
    if not REALISTIC:
        return name
    forms = PERSON_FORMS.get(name) or BRAND_FORMS.get(name)
    return rng.choice(forms) if forms else name


def _realistic_card(name: str, branch: str, hhmm: str, day: date, rng: random.Random) -> str:
    """Card-line furniture the extractor had to strip from real statements."""
    style = rng.randrange(4)
    if style == 0:  # masked PAN mid-line and an "Orig date" tail
        line = f"{name} {rng.randint(400000, 499999)} ****** {rng.randint(1000, 9999)} Orig date {day:%d/%m/%Y}"
    elif style == 1:  # name printed twice, a status word mid-line
        short = name.split()[0].title().replace(" ", "")
        line = f"{name.replace(' ', '_')} {short} {rng.choice(('pending', 'approved'))} {branch.title()}"
    elif style == 2:  # branch with the time glued on
        line = f"POS W/D {name.title()} {branch.title()} A-{hhmm}"
    else:
        line = f"{name.title()} {branch.title()} NZL"
    if rng.random() < 0.3:  # lone card-present / debit indicator
        line += f" {rng.choice('CD')}"
    return line


def pdf_description(name: str, kind: str, bank: str, day: date, rng: random.Random) -> str:
    """What a text PDF statement prints for one payment, in one bank's style."""
    branch = rng.choice(BRANCHES)
    hhmm = f"{rng.randint(7, 21):02d}:{rng.randint(0, 59):02d}"
    ddmon = f"{day.day:02d}{MONTHS[day.month - 1]}"
    card = f"4835-****-****-{rng.randint(1000, 9999)}"
    name = _pdf_name(name, rng)
    if REALISTIC and rng.random() < 0.5:
        if kind == "card":
            return _realistic_card(name, branch, hhmm, day, rng)
        if kind == "dd":
            return f"Direct Debit -{name}"
        if kind == "ap":
            return f"PAY {name}"
        if kind == "bp":
            return f"Bill Payment {name}"
    if kind == "card":
        return {
            "ANZ": f"{name.title()} {branch.title()} NZL",
            "ASB": f"POS W/D {name} {branch}-{hhmm}",
            "BNZ": f"EFTPOS {name} {branch} {ddmon}",
            "WESTPAC": f"{card} Df {name} {branch}",
        }[bank]
    if kind == "dd":
        return {
            "ANZ": f"{name} D/D {_ref(rng)}",
            "ASB": f"D/D {name} {_ref(rng)}",
            "BNZ": f"DIRECT DEBIT {name} REF {_ref(rng)}",
            "WESTPAC": f"DD {name} {_ref(rng)}",
        }[bank]
    if kind == "ap":
        return {
            "ANZ": f"AP#{rng.randint(1000, 99999)} {name}",
            "ASB": f"A/P {name} {_ref(rng)}",
            "BNZ": f"AUTOMATIC PAYMENT {name}",
            "WESTPAC": f"AUTO PAY {name} {ddmon}",
        }[bank]
    if kind == "bp":
        return {
            "ANZ": f"BILL PAYMENT {name} {_ref(rng)}",
            "ASB": f"BP {name} {_ref(rng)}",
            "BNZ": f"{name} BILL PMT {_ref(rng)}",
            "WESTPAC": f"INTERNET BP {name} {ddmon}",
        }[bank]
    if kind == "tfr":
        return {
            "ANZ": f"TRANSFER TO {_acct(rng)} {name}",
            "ASB": f"TFR OUT {_acct(rng)} {name}",
            "BNZ": f"INTERNET XFR {name} {_acct(rng)}",
            "WESTPAC": f"ONLINE BANKING TRANSFER TO {_acct(rng)} {name}",
        }[bank]
    raise ValueError(f"unknown payment kind {kind!r}")


def split_merchants(rng: random.Random) -> dict[str, str]:
    """Merchant -> 'A' (seen in training), 'B_dev' or 'B_test' (never trained on).

    Per category, two merchants are held out for dev and two others for
    test, so the test set's new merchants are new to every tuning decision
    made on dev as well.
    """
    group = {}
    for category in CATEGORIES:
        names = [m[0] for m in MERCHANTS[category]]
        held_out = rng.sample(names, 4)
        for name in names:
            group[name] = "A"
        for name in held_out[:2]:
            group[name] = "B_dev"
        for name in held_out[2:]:
            group[name] = "B_test"
    return group


def make_rows(split: str, n: int, groups: tuple[str, ...], merchant_group: dict[str, str], rng: random.Random) -> list[dict]:
    pools = {
        g: [
            (category, merchant)
            for category in CATEGORIES
            for merchant in MERCHANTS[category]
            if merchant_group[merchant[0]] == g
        ]
        for g in groups
    }
    rows = []
    for i in range(n):
        # An applicant's statement is mostly merchants the model has never
        # seen, so held-out splits draw half their rows from new merchants.
        g = groups[0] if len(groups) == 1 or rng.random() >= UNSEEN_SHARE else groups[1]
        category, (name, kinds, (low, high)) = rng.choice(pools[g])
        kind = rng.choice(kinds)
        bank = rng.choice(BANKS)
        day = START + timedelta(days=rng.randrange(DAYS))
        rows.append({
            "txn_id": f"{split}-{i:05d}",
            "merchant": name,
            "merchant_group": merchant_group[name],
            "bank": bank,
            "kind": kind,
            "date": day.isoformat(),
            "amount": round(rng.uniform(low, high), 2),
            "category": category,
            "csv_description": _csv_description({"payee": name, "type": CSV_TYPE[kind]}, outflow=True),
            "pdf_description": pdf_description(name, kind, bank, day, rng),
        })
    return rows


def main() -> None:
    rng = random.Random(SEED)
    merchant_group = split_merchants(rng)
    splits = {
        "train": ("A",),
        "val": ("A",),
        "dev": ("A", "B_dev"),
        "test": ("A", "B_test"),
    }
    for split, groups in splits.items():
        rows = make_rows(split, SIZES[split], groups, merchant_group, rng)
        path = OUT / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
