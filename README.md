# DesirePath

Simulate how people naturally cut across lawns to form *desire paths*, and **watch them emerge round by round**.

## What's new 
- **Record frames** each round and **scrub** with a slider.
- View **Cost Map**, **Traffic Heatmap**, and **Paths Overlay** for any frame.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## How it works (recap)
- Grid with **pavement** and **grass**; walkers use A* on current cost map.
- Each traversal **wears** grass (reducing its cost to a min floor), creating self-reinforcing trails.
- With probability ε, walkers **explore** via a random waypoint.

## Experiments
- High wear, low ε → fast single corridor.
- Low wear, higher ε → multiple fuzzy trails.
- Toggle **diagonal pavement** to seed branch points.