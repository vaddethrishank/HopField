"""Pytest plugin that applies a previously generated list of node IDs."""
from __future__ import annotations

import json
import os
from pathlib import Path


def pytest_collection_modifyitems(session, config, items):
    order_file = os.environ.get("TEST_PRIORITY_ORDER_FILE")
    if not order_file:
        return
    path = Path(order_file)
    if not path.is_file():
        raise RuntimeError(f"TEST_PRIORITY_ORDER_FILE does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodeids = payload.get("ordered_nodeids", [])
    if not isinstance(nodeids, list):
        raise RuntimeError("Ordering JSON must contain an ordered_nodeids list")
    order = {nodeid: index for index, nodeid in enumerate(nodeids)}
    original_positions = {id(item): position for position, item in enumerate(items)}
    items.sort(key=lambda item: (order.get(item.nodeid, len(order)), original_positions[id(item)]))
    print("\n[prioritisation] Applied test order:")
    for position, item in enumerate(items, start=1):
        print(f"  {position:>2}. {item.nodeid}")
