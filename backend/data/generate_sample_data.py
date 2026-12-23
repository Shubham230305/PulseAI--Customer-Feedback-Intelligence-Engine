"""Generate a synthetic demonstration dataset for PulseAI.

All rows created by this script are SYNTHETIC DEMONSTRATION DATA intended
exclusively for local testing, UI previews, and pipeline validation.
Sentiment and priority labels produced here are synthetic and must NOT be
presented as real-world ground truth or production benchmark accuracy.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
OUTPUT_PATH = Path(__file__).parent / "sample_feedback.csv"

PRODUCTS = ["PulseCloud", "PulseMobile", "PulsePay", "PulseHome", "PulseDesk"]

# Each entry: (category, sentiment, priority, rating_choices, templates)
TEMPLATES: list[tuple[str, str, str, list[int], list[str]]] = [
    # --- Delivery issues ---
    (
        "Delivery",
        "Negative",
        "High",
        [1, 2],
        [
            "My order arrived {days} days late with no proactive update from the courier.",
            "Tracking stopped updating for a whole week and the package finally showed up damaged.",
            "Express shipping was paid for, yet delivery took over {days} days beyond the estimate.",
            "The parcel was left at the wrong apartment building and customer service took ages to locate it.",
            "Box arrived crushed and one accessory was missing from the shipment.",
            "Repeated delivery delays on {product} orders are becoming really frustrating.",
            "Courier marked the package delivered two days before it actually arrived at my doorstep.",
            "Still waiting on my replacement unit after the first shipment was lost in transit.",
        ],
    ),
    (
        "Delivery",
        "Positive",
        "Low",
        [5],
        [
            "Fast next-day delivery and the {product} packaging felt super secure.",
            "Arrived two days ahead of schedule with accurate live tracking updates.",
            "Eco-friendly packaging kept everything intact and delivery was right on time.",
            "Smooth doorstep delivery and the courier even called ahead to confirm.",
        ],
    ),
    # --- Technical / App Performance / Crashes ---
    (
        "Technical",
        "Negative",
        "Critical",
        [1],
        [
            "Since the latest update, {product} crashes immediately on launch every single time.",
            "App freezes on the checkout screen and I was charged twice without an order confirmation!",
            "Complete outage when syncing data on {product}; we lost access during a client demo.",
            "Two-factor authentication keeps rejecting valid codes and locked me out of my account.",
            "Severe memory leak causes {product} to crash after five minutes of use on iOS.",
            "Payment gateway timed out mid-transaction and still deducted money from my card.",
            "Data export fails with a 500 server error whenever there are more than 500 records.",
            "Urgent bug: webhook notifications stopped firing completely since last Tuesday.",
        ],
    ),
    (
        "Technical",
        "Negative",
        "High",
        [1, 2],
        [
            "Dashboard takes over 15 seconds to load even on a fast fiber connection.",
            "Search filters randomly reset after scrolling down the results list.",
            "Battery drain on {product} doubled after the v4.2 update.",
            "Notifications arrive hours late or do not show up at all on Android.",
            "Dark mode contrast makes several dropdown labels almost impossible to read.",
            "CSV import breaks whenever a text field contains commas or Unicode characters.",
            "Offline mode silently discards edits instead of syncing them when I reconnect.",
            "Video calls inside {product} keep stuttering and dropping audio every few minutes.",
        ],
    ),
    # --- Pricing & Billing ---
    (
        "Pricing",
        "Negative",
        "High",
        [1, 2],
        [
            "Renewal price jumped by 35% with almost no advance notice or added features.",
            "Cancelled my subscription last month yet I was billed again this billing cycle.",
            "Hidden seat fees make {product} much more expensive than advertised on the landing page.",
            "Refund for the duplicate invoice has been pending for over three weeks.",
            "Starter tier removed API access without grandfathering existing loyal customers.",
            "Too pricey for small teams now that basic analytics requires the Enterprise plan.",
        ],
    ),
    (
        "Pricing",
        "Neutral",
        "Medium",
        [3],
        [
            "Pricing for {product} is fair compared to competitors, though annual billing feels steep upfront.",
            "The mid-tier plan covers most needs, but I wish there were a pay-as-you-go option.",
            "Cost is acceptable for the value delivered, though add-on modules get expensive quickly.",
            "Standard tier does the job for our budget; nothing surprising good or bad about the invoice.",
        ],
    ),
    (
        "Pricing",
        "Positive",
        "Low",
        [4, 5],
        [
            "Transparent pricing and switching to the annual plan saved our team nearly 20%.",
            "Great value for money — {product} replaced three separate tools we used to pay for.",
            "Flexible starter plan made it easy to try before upgrading our whole department.",
        ],
    ),
    # --- Customer Support ---
    (
        "Customer Support",
        "Negative",
        "High",
        [1, 2],
        [
            "Waited 48 hours for a ticket reply only to receive a generic copy-pasted FAQ link.",
            "Chatbot looped endlessly and would not connect me to a live support agent.",
            "Support closed my unresolved billing ticket without asking if the issue was fixed.",
            "Three different agents gave me contradictory instructions on resetting my workspace.",
            "Phone support kept disconnecting after 20 minutes on hold.",
            "No escalation path for urgent production issues on the standard support tier.",
        ],
    ),
    (
        "Customer Support",
        "Positive",
        "Low",
        [5],
        [
            "Maya from customer support resolved my migration issue in under ten minutes!",
            "Best support experience I have had all year — friendly, knowledgeable, and thorough.",
            "Live chat agent stayed on the line until our webhook integration worked cleanly.",
            "Quick follow-up email confirmed my refund was processed within two business hours.",
        ],
    ),
    # --- Product Quality & UX ---
    (
        "Product Quality",
        "Positive",
        "Low",
        [4, 5],
        [
            "Build quality of {product} is outstanding and it feels noticeably sturdier than older models.",
            "Really impressed by how intuitive the new onboarding flow and workspace layout are.",
            "Reliability has been rock solid for six months straight with zero unexpected downtime.",
            "Love the clean interface and snappy keyboard shortcuts; saves our team hours every week.",
            "Setup took less than ten minutes and the documentation actually matches the UI.",
            "The latest analytics widgets are crisp, accurate, and easy to share with stakeholders.",
            "Consistently dependable hardware and thoughtful design details throughout {product}.",
        ],
    ),
    (
        "Product Quality",
        "Negative",
        "Medium",
        [2],
        [
            "Finish scratches far too easily even during normal desk use.",
            "Settings menu is cluttered and buries essential privacy controls four levels deep.",
            "The plastic latch feels flimsy compared to the previous generation of {product}.",
            "Documentation is outdated and references buttons that no longer exist in the app.",
            "Onboarding checklist skips key integration steps and confuses new teammates.",
        ],
    ),
    (
        "Product Quality",
        "Neutral",
        "Low",
        [3],
        [
            "{product} works fine for day-to-day basics, though it lacks a few power-user shortcuts.",
            "Design is clean enough; performance is average compared to similar tools we tested.",
            "No major complaints so far, just hoping future updates expand reporting customization.",
            "Decent overall product that meets expectations without standing out in any huge way.",
            "The interface is workable once you learn where everything lives, which takes a couple days.",
            "Features cover our core workflow; we neither love nor dislike the recent redesign.",
            "Solid middle-of-the-road option for small teams getting started.",
        ],
    ),
    # --- Reliability ---
    (
        "Reliability",
        "Negative",
        "Critical",
        [1],
        [
            "Unexpected downtime hit our team twice this week right during peak business hours.",
            "Service keeps dropping connections and throwing gateway timeout errors all afternoon.",
            "Scheduled maintenance ran three hours over without any status page update.",
        ],
    ),
    (
        "Reliability",
        "Neutral",
        "Medium",
        [3],
        [
            "Uptime has been mostly steady lately with only one brief hiccup earlier this month.",
            "Reliability is acceptable overall, though status alerts could arrive a bit sooner.",
        ],
    ),
]

# Deliberate emerging issue spike in the last 14 days (for genuine algorithmic detection!)
EMERGING_SPIKE_TEMPLATES = [
    "Checkout payment fails with error code 402 on {product} after the latest security patch.",
    "Unable to complete checkout — payment page freezes and triggers duplicate card charges.",
    "Card payment verification keeps failing during {product} checkout on Chrome and Safari.",
    "Customers cannot finish checkout because the payment token expires immediately.",
    "Latest update broke Apple Pay and credit card checkout; error 402 appears every time.",
    "Payment gateway error during checkout caused three failed orders in a row today.",
    "Checkout keeps spinning infinitely after clicking Pay Now on {product}.",
    "Billing charge appeared twice when checkout payment failed with an unknown gateway error.",
]


def generate_dataset(output_path: Path = OUTPUT_PATH, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    end_date = date(2026, 12, 20)
    start_date = end_date - timedelta(days=119)  # 120-day window

    rows: list[dict] = []
    idx = 1

    # 1. Baseline 210 varied records across 120 days
    for _ in range(210):
        category, sentiment, priority, ratings, templates = rng.choice(TEMPLATES)
        product = rng.choice(PRODUCTS)
        text = rng.choice(templates).format(
            product=product,
            days=rng.randint(3, 10),
        )
        # Slightly bias toward occasional duplicate/near-duplicate realism
        offset_days = rng.randint(0, 119)
        dt = start_date + timedelta(days=offset_days)
        rating = rng.choice(ratings)
        rows.append(
            {
                "feedback_id": f"FB-{idx:04d}",
                "feedback_text": text,
                "date": dt.isoformat(),
                "product": product,
                "category": category,
                "rating": rating,
                "sentiment": sentiment,
                "priority": priority,
                "is_synthetic": True,
            }
        )
        idx += 1

    # 2. Inject a couple of real exact duplicates to showcase duplicate detection
    for dup_src in [rows[4], rows[18], rows[42]]:
        dup_copy = dict(dup_src)
        dup_copy["feedback_id"] = f"FB-{idx:04d}"
        rows.append(dup_copy)
        idx += 1

    # 3. Inject an organic emerging checkout/payment outage spike in the final 12 days
    spike_start = end_date - timedelta(days=11)
    for i in range(18):
        dt = spike_start + timedelta(days=rng.randint(0, 11))
        product = rng.choice(["PulsePay", "PulseCloud", "PulseMobile"])
        text = rng.choice(EMERGING_SPIKE_TEMPLATES).format(product=product)
        rows.append(
            {
                "feedback_id": f"FB-{idx:04d}",
                "feedback_text": text,
                "date": dt.isoformat(),
                "product": product,
                "category": "Technical",
                "rating": 1,
                "sentiment": "Negative",
                "priority": "Critical",
                "is_synthetic": True,
            }
        )
        idx += 1

    # Sort chronologically and re-assign clean IDs
    rows.sort(key=lambda r: (r["date"], r["feedback_id"]))
    for n, row in enumerate(rows, start=1):
        row["feedback_id"] = f"FB-{n:04d}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "feedback_id",
        "feedback_text",
        "date",
        "product",
        "category",
        "rating",
        "sentiment",
        "priority",
        "is_synthetic",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


if __name__ == "__main__":
    generated = generate_dataset()
    print(f"Generated {len(generated)} synthetic demonstration records -> {OUTPUT_PATH}")
