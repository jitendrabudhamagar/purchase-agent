"""
Demo 8.1 – Dynamic Resumable AI Procurement Agent

Improvements over demo8.1:
  Task 1 — Dynamic quantity extracted from request; get_unit_price() tool called
           once per vendor by the LLM; totals calculated from actual quantity.
  Task 2 — Conditional interrupt: orders ≤ €10,000 skip approval entirely.
  Task 3 — Rejection is a proper graph outcome; notify_employee receives full context.
  Task 4 — Live laptop data fetched from dummyjson.com; cheapest in-stock product
           wins; falls back to hardcoded prices if the API is unreachable.

Usage:
  python 8.1-demo-purchase-agent.py              # First run  — steps 1-3 (+ approval if >€10k)
  python 8.1-demo-purchase-agent.py --resume     # Second run — supply manager decision
"""

import sys
import os
import re
import sqlite3
import time
import json
import warnings
from typing import Annotated, TypedDict, Optional

import requests
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command


# ──────────────────────────────────────────────────────────────────────────────
# State
# ──────────────────────────────────────────────────────────────────────────────

class ProcurementState(TypedDict):
    request: str
    quantity: int
    vendors: list[dict]          # [{name, id, category, rating, product_name, unit_price}]
    quotes: list[dict]           # [{vendor, product_name, unit_price, total, delivery_days}]
    best_quote: dict
    approval_status: str         # "approved …" | "rejected …" | "" (not yet decided)
    rejection_reason: str        # populated only on rejection
    po_number: str
    notification: str


# ──────────────────────────────────────────────────────────────────────────────
# Task 4 — Live product lookup from dummyjson.com
# ──────────────────────────────────────────────────────────────────────────────

# Fallback prices used if the API is unreachable
_FALLBACK_PRICES: dict[str, float] = {
    "Dell":   248.0,
    "Lenovo": 235.0,
    "HP":     259.0,
}

_DELIVERY_DAYS: dict[str, int] = {
    "Dell":   5,
    "Lenovo": 7,
    "HP":     4,
}


def _fetch_laptops_from_api() -> list[dict]:
    """
    Fetch laptop products from dummyjson.com.
    Returns a list of product dicts, or [] on failure.
    """
    try:
        resp = requests.get(
            "https://dummyjson.com/products/category/laptops",
            timeout=8,
        )
        resp.raise_for_status()
        products = resp.json().get("products", [])
        return products
    except Exception as exc:
        warnings.warn(f"[dummyjson] API fetch failed: {exc}. Using fallback prices.")
        return []


def _pick_best_product_for_vendor(vendor_name: str, products: list[dict]) -> Optional[dict]:
    """
    From the full product list, find the cheapest product loosely associated
    with the vendor brand that has stock (availabilityStatus not 'Out of Stock').

    dummyjson products don't have a 'vendor' field, so we match by brand or title.
    """
    candidates = [
        p for p in products
        if vendor_name.lower() in p.get("brand", "").lower()
        or vendor_name.lower() in p.get("title", "").lower()
    ]
    in_stock = [
        p for p in candidates
        if p.get("availabilityStatus", "").lower() != "out of stock"
    ]
    if not in_stock:
        return None
    return min(in_stock, key=lambda p: p["price"])


# ──────────────────────────────────────────────────────────────────────────────
# Task 1 — Tool: get_unit_price
# ──────────────────────────────────────────────────────────────────────────────

# Populated once per graph run so the tool closure can access live data.
_live_products: list[dict] = []


@tool
def get_unit_price(vendor: str) -> dict:
    """
    Return the unit price and product name for a given laptop vendor.

    Args:
        vendor: Vendor name, e.g. "Dell", "Lenovo", "HP".

    Returns:
        A dict with keys: vendor, product_name, unit_price, delivery_days.
    """
    best = _pick_best_product_for_vendor(vendor, _live_products)
    if best:
        return {
            "vendor": vendor,
            "product_name": best["title"],
            "unit_price": float(best["price"]),
            "delivery_days": _DELIVERY_DAYS.get(vendor, 7),
        }
    # Fallback
    warnings.warn(f"[get_unit_price] No live product for '{vendor}'. Using fallback.")
    return {
        "vendor": vendor,
        "product_name": f"{vendor} Laptop (fallback)",
        "unit_price": _FALLBACK_PRICES.get(vendor, 300.0),
        "delivery_days": _DELIVERY_DAYS.get(vendor, 7),
    }


# ──────────────────────────────────────────────────────────────────────────────
# LLM with tools bound
# ──────────────────────────────────────────────────────────────────────────────

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
llm_with_tools = llm.bind_tools([get_unit_price])


# ──────────────────────────────────────────────────────────────────────────────
# Helper — extract quantity from free-text request
# ──────────────────────────────────────────────────────────────────────────────

def _extract_quantity(request: str) -> int:
    """
    Parse the first integer found in the request string.
    Falls back to 1 if nothing is found.
    """
    match = re.search(r"\b(\d+)\b", request)
    return int(match.group(1)) if match else 1


# ──────────────────────────────────────────────────────────────────────────────
# Node functions
# ──────────────────────────────────────────────────────────────────────────────

def lookup_vendors(state: ProcurementState) -> dict:
    """Step 1: Identify approved vendors and seed live product data."""
    global _live_products
    print("\n[Step 1] Looking up approved vendors and fetching live laptop data...")

    # Task 4 — fetch once, reuse in tool calls
    _live_products = _fetch_laptops_from_api()
    if _live_products:
        print(f"   Fetched {len(_live_products)} laptop products from dummyjson.com")
    else:
        print("   ⚠  Using hardcoded fallback prices (API unavailable)")

    quantity = _extract_quantity(state["request"])
    print(f"   Parsed quantity from request: {quantity} units")

    vendors = [
        {"name": "Dell",   "id": "V-001", "category": "laptops", "rating": 4.5},
        {"name": "Lenovo", "id": "V-002", "category": "laptops", "rating": 4.3},
        {"name": "HP",     "id": "V-003", "category": "laptops", "rating": 4.1},
    ]
    for v in vendors:
        print(f"   Approved vendor: {v['name']} (rating {v['rating']})")

    return {"vendors": vendors, "quantity": quantity}


def fetch_pricing(state: ProcurementState) -> dict:
    """
    Step 2 — Task 1: LLM calls get_unit_price() once per vendor via tool use.
    Totals are calculated from the parsed quantity.
    """
    print(f"\n[Step 2] Fetching pricing via LLM tool calls (qty={state['quantity']})...")

    vendor_names = [v["name"] for v in state["vendors"]]
    prompt = (
        f"You are a procurement assistant. Call get_unit_price once for each of these "
        f"vendors: {', '.join(vendor_names)}. Return only the tool calls, no prose."
    )

    quotes: list[dict] = []
    tool_results: dict[str, dict] = {}

    # First LLM call — expect tool_call messages back
    response = llm_with_tools.invoke(prompt)

    for tc in response.tool_calls:
        vendor_arg = tc["args"]["vendor"]
        result = get_unit_price.invoke(tc["args"])
        tool_results[vendor_arg] = result

    # If the LLM returned tool calls we already have results; if it somehow
    # returned nothing (safety net), call tools directly.
    if not tool_results:
        warnings.warn("LLM returned no tool calls; falling back to direct tool calls.")
        for name in vendor_names:
            tool_results[name] = get_unit_price.invoke({"vendor": name})

    qty = state["quantity"]
    for vendor_name, data in tool_results.items():
        total = round(data["unit_price"] * qty, 2)
        quote = {
            "vendor": vendor_name,
            "product_name": data["product_name"],
            "unit_price": data["unit_price"],
            "total": total,
            "delivery_days": data["delivery_days"],
        }
        quotes.append(quote)
        print(
            f"   {vendor_name}: {data['product_name']} — "
            f"€{data['unit_price']:.2f}/unit × {qty} = €{total:,.2f} "
            f"({data['delivery_days']}d delivery)"
        )

    return {"quotes": quotes}


def compare_quotes(state: ProcurementState) -> dict:
    """Step 3: Pick the cheapest quote."""
    print("\n[Step 3] Comparing quotes...")
    best = min(state["quotes"], key=lambda q: q["total"])
    most_expensive = max(q["total"] for q in state["quotes"])
    savings = round(most_expensive - best["total"], 2)
    print(f"   Best quote: {best['vendor']} — {best['product_name']} at €{best['total']:,.2f}")
    print(f"   (Saves €{savings:,.2f} vs most expensive option)")
    return {"best_quote": best}


def route_after_compare(state: ProcurementState) -> str:
    """
    Task 2 — Conditional routing after compare_quotes.
    Orders ≤ €10,000 skip approval entirely.
    """
    total = state["best_quote"]["total"]
    if total > 10_000:
        print(f"\n[Router] Total €{total:,.2f} exceeds €10,000 → requires approval")
        return "request_approval"
    print(f"\n[Router] Total €{total:,.2f} is within budget → auto-approved, skipping approval")
    return "submit_purchase_order"


def request_approval(state: ProcurementState) -> dict:
    """Step 4 (conditional): Human-in-the-loop approval for orders > €10,000."""
    best = state["best_quote"]
    amount_str    = f"€{best['total']:,.2f}"
    delivery_str  = f"{best['delivery_days']} business days"
    qty           = state["quantity"]

    print(f"\n[Step 4] Order exceeds €10,000 — requesting manager approval...")
    print(f"   ┌─────────────────────────────────────────────────────┐")
    print(f"   │  APPROVAL NEEDED                                    │")
    print(f"   │  Vendor:   {best['vendor']:<41}│")
    print(f"   │  Product:  {best['product_name'][:41]:<41}│")
    print(f"   │  Amount:   {amount_str:<41}│")
    print(f"   │  Items:    {qty} units                                  │")
    print(f"   │  Delivery: {delivery_str:<41}│")
    print(f"   └─────────────────────────────────────────────────────┘")

    decision = interrupt({
        "message": (
            f"Approve purchase of {qty} × {best['product_name']} "
            f"from {best['vendor']} for {amount_str}?"
        ),
        "vendor":  best["vendor"],
        "product": best["product_name"],
        "amount":  best["total"],
        "qty":     qty,
    })

    print(f"\n[Step 4] Manager responded: {decision}")
    return {"approval_status": decision}


def route_after_approval(state: ProcurementState) -> str:
    """
    Task 3 — Conditional routing after request_approval.
    Rejection goes directly to notify_employee (skips PO creation).
    """
    status = state.get("approval_status", "").lower()
    if "reject" in status:
        print(f"\n[Router] Manager rejected the purchase → skipping PO, notifying employee")
        return "notify_employee"
    print(f"\n[Router] Purchase approved → submitting PO")
    return "submit_purchase_order"


def submit_purchase_order(state: ProcurementState) -> dict:
    """Step 5: Submit PO to ERP (only reached on approval or auto-approve)."""
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)
    po_number = "PO-2026-00342"
    print(f"   Purchase order created: {po_number}")
    print(f"   Vendor:  {state['best_quote']['vendor']}")
    print(f"   Product: {state['best_quote']['product_name']}")
    print(f"   Amount:  €{state['best_quote']['total']:,.2f}")
    return {"po_number": po_number, "rejection_reason": ""}


def notify_employee(state: ProcurementState) -> dict:
    """Step 6: LLM drafts a contextual notification — handles approval AND rejection."""
    print("\n[Step 6] Notifying employee...")

    best   = state.get("best_quote", {})
    status = state.get("approval_status", "").lower()
    qty    = state.get("quantity", 0)

    # Task 3 — rejection branch: no PO number exists, pass reason clearly
    if "reject" in status:
        reason = state.get("approval_status", "budget constraints")
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request for {qty} × {best.get('product_name', 'laptops')} "
            f"(€{best.get('total', 0):,.2f} total) was rejected by the manager. "
            f"Reason given: '{reason}'. Be empathetic but concise."
        )
    else:
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request has been approved and processed. "
            f"Details: {qty} × {best.get('product_name', 'laptops')} "
            f"from {best.get('vendor', 'N/A')}, "
            f"€{best.get('total', 0):,.2f} total, "
            f"PO number {state.get('po_number', 'N/A')}, "
            f"delivery in {best.get('delivery_days', '?')} business days."
        )

    response = llm.invoke(prompt)
    notification = response.content
    print(f"   Employee notification:\n   \"{notification}\"")
    return {"notification": notification}


# ──────────────────────────────────────────────────────────────────────────────
# Build the graph
# ──────────────────────────────────────────────────────────────────────────────
#
#   START → lookup_vendors → fetch_pricing → compare_quotes
#               ↓ (conditional)
#         request_approval (INTERRUPT if >€10k)
#               ↓ (conditional)            ↘ (rejected)
#         submit_purchase_order          notify_employee
#               ↓                              ↓
#         notify_employee ──────────────────► END

builder = StateGraph(ProcurementState)

builder.add_node("lookup_vendors",        lookup_vendors)
builder.add_node("fetch_pricing",         fetch_pricing)
builder.add_node("compare_quotes",        compare_quotes)
builder.add_node("request_approval",      request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("notify_employee",       notify_employee)

builder.add_edge(START,              "lookup_vendors")
builder.add_edge("lookup_vendors",   "fetch_pricing")
builder.add_edge("fetch_pricing",    "compare_quotes")

# Task 2 — conditional: skip approval if ≤ €10k
builder.add_conditional_edges(
    "compare_quotes",
    route_after_compare,
    {
        "request_approval":      "request_approval",
        "submit_purchase_order": "submit_purchase_order",
    },
)

# Task 3 — conditional: skip PO if rejected
builder.add_conditional_edges(
    "request_approval",
    route_after_approval,
    {
        "submit_purchase_order": "submit_purchase_order",
        "notify_employee":       "notify_employee",
    },
)

builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("notify_employee",       END)


# ──────────────────────────────────────────────────────────────────────────────
# Checkpointer
# ──────────────────────────────────────────────────────────────────────────────

DB_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-2"
config    = {"configurable": {"thread_id": THREAD_ID}}


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run_first_invocation(graph):
    print("=" * 62)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 62)

    request = "Order 46 laptops for the sales team" #quantity is defined here
    print(f'\nEmployee request: "{request}"\n')

    result = graph.invoke({"request": request}, config)

    # If the graph completed without interrupt (small order), we're done
    if result.get("notification"):
        print("\n" + "=" * 60)
        print("PROCUREMENT COMPLETE (no approval needed)")
        print("=" * 60)
        print(f"\n  PO Number: {result.get('po_number', 'N/A')}")
        print(f"  Total:     €{result.get('best_quote', {}).get('total', 0):,.2f}")
    else:
        # Graph suspended at interrupt
        print("\n" + "=" * 62)
        print("AGENT SUSPENDED — waiting for manager approval")
        print("=" * 62)
        print(f"\n  Checkpoint DB : {DB_PATH}")
        print(f"  Thread ID     : {THREAD_ID}")
        print("\n  To approve,  run:  python 8.1-demo-purchase-agent.py --resume")
        print("  To reject,   run:  python 8.1-demo-purchase-agent.py --resume --reject\n")


def run_second_invocation(graph, reject: bool = False):
    print("=" * 62)
    print("  SECOND INVOCATION — Manager responds")
    print("=" * 62)

    saved = graph.get_state(config)
    if not saved or not saved.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nRestoring state from checkpoint...")
    print(f"  ✓ Request:  {saved.values.get('request', 'N/A')}")
    print(f"  ✓ Quantity: {saved.values.get('quantity', 'N/A')}")
    print(f"  ✓ Vendors:  {len(saved.values.get('vendors', []))} found")
    best = saved.values.get("best_quote", {})
    print(f"  ✓ Best quote: {best.get('vendor', 'N/A')} — {best.get('product_name', 'N/A')} @ €{best.get('total', 0):,.2f}")
    print(f"\n  Steps 1-3 are NOT re-executed — state loaded from SQLite.\n")

    if reject:
        decision = "Rejected — over budget for this quarter."
        print("Manager clicks [REJECT] ...")
    else:
        decision = "Approved — go ahead with the purchase."
        print("Manager clicks [APPROVE] ...")
    time.sleep(1)

    result = graph.invoke(Command(resume=decision), config)

    print("\n" + "=" * 62)
    print("PROCUREMENT COMPLETE")
    print("=" * 62)
    print(f"\n  Approval:  {result.get('approval_status', 'N/A')}")
    po = result.get("po_number", "")
    if po and po != "":
        print(f"  PO Number: {po}")
    print(f"  Vendor:    {result.get('best_quote', {}).get('vendor', 'N/A')}")
    print(f"  Product:   {result.get('best_quote', {}).get('product_name', 'N/A')}")
    print(f"  Total:     €{result.get('best_quote', {}).get('total', 0):,.2f}")
    print()


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv
    reject_mode = "--reject" in sys.argv

    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print("(Cleaned up old checkpoint DB)")

    conn         = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph        = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            run_second_invocation(graph, reject=reject_mode)
        else:
            run_first_invocation(graph)
    finally:
        conn.close()