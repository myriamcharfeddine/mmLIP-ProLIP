#!/usr/bin/env python3
"""
Live-updating plot of mmLIP train loss.

‣ Launch this once, in a separate terminal:
      python watch_loss.py

‣ The training loop must append to
      /mnt/vita/scratch/vita-students/users/myriam/prolip/logs/train_loss.csv
  exactly one line per step:
      <unix_time>,<epoch>,<global_step>,<loss>
"""

import pathlib, time
import pandas as pd
import matplotlib.pyplot as plt

# ─────────────────────────── paths & params ────────────────────────────
LOG_PATH = pathlib.Path("/Users/myriam/Desktop/train_loss.csv")  # or wherever you save it

REFRESH_S  = 5          # seconds between file polls
ROLLING_N  = 200        # rolling-mean window for smoother curve (set None to disable)
# ────────────────────────────────────────────────────────────────────────

plt.ion()                              # interactive mode on
fig, ax = plt.subplots(figsize=(8, 4))
line_raw,  = ax.plot([], [], label="raw")
line_avg,  = ax.plot([], [], label=f"rolling-{ROLLING_N}" if ROLLING_N else "")
ax.set_xlabel("global step")
ax.set_ylabel("loss")
ax.set_title("mmLIP training loss")
ax.grid(True, alpha=0.3)
if ROLLING_N:
    ax.legend()

last_size = 0

def refresh():
    """Read new data & refresh the plot."""
    global last_size
    try:
        size = LOG_PATH.stat().st_size
    except FileNotFoundError:
        return  # file not yet created by training loop

    if size == last_size:        # nothing new → skip
        return
    last_size = size

    df = pd.read_csv(
        LOG_PATH,
        names=["ts", "epoch", "step", "loss"],
        dtype={"epoch": int, "step": int, "loss": float},
    )
    line_raw.set_data(df["step"], df["loss"])

    if ROLLING_N:
        rolling = df["loss"].rolling(ROLLING_N).mean()
        line_avg.set_data(df["step"], rolling)

    ax.relim()
    ax.autoscale_view()
    fig.canvas.draw()
    fig.canvas.flush_events()

print(f"Watching {LOG_PATH}  (Ctrl-C to exit)")
try:
    while True:
        refresh()
        time.sleep(REFRESH_S)
except KeyboardInterrupt:
    print("\nStopped watcher.")
