"""How old the L515's frames are when the tracker can use them, per color rate, on this machine.

    python -m inference.perception.l515_latency [--serial ...] [--seconds 6]

Per color rate the camera offers: each sensor's age on arrival, the age of the color and depth pair once both are there and
once it is rectified, the time between a pair's two captures, and the share of depth frames that gave a pair. The ages are
against the capture time on the host clock (librealsense's global time). Choose the rate with the smaller rectified
age and no lost frames: ``--l515-color-fps`` of fp_viewer / fp_live / book_twin. Nothing else may use the camera."""

from __future__ import annotations

import argparse
import time

import numpy as np

from .fp_live import L515Source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", default="")
    parser.add_argument("--seconds", type=float, default=6.0, help="measured per color rate, after 2 s of settling")
    args = parser.parse_args()
    print(f"{'color':>8} {'':>14} {'color':>8} {'depth':>8} {'pair':>8} {'rectified':>10} {'apart':>8}   pairs / depth period")
    for rate in (30, 60):
        try:
            source = L515Source(serial=args.serial, color_fps=rate, depth_preset="short-range", require_capture_time=True)
        except RuntimeError as error:
            print(f"{rate:>4} fps: {error}")
            continue
        try:
            settled = time.monotonic() + 2.0
            while time.monotonic() < settled:
                source.newest()
            for ages in source.arrival_age_s.values():
                ages.clear()
            pair, ready, apart, stamps, end = [], [], [], [], time.monotonic() + args.seconds
            while time.monotonic() < end:
                frame = source.newest()
                ready.append(time.time() - frame.stamp)
                pair.append(frame.received - frame.stamp)
                apart.append(abs(frame.depth_stamp - frame.stamp))
                stamps.append(frame.stamp)
        finally:
            source.close()
        columns = [np.array(source.arrival_age_s[name]) for name in ("color", "depth")] + [np.array(v) for v in (pair, ready, apart)]
        for label, q in (("median", 50), ("95 %", 95)):
            values = [1e3 * np.percentile(column, q) for column in columns]
            print(f"{rate:>4} fps {label:>14} " + " ".join(f"{v:8.1f}" for v in values[:3]) + f" {values[3]:10.1f} {values[4]:8.1f}"
                  + (f"   {len(stamps) / ((stamps[-1] - stamps[0]) * 30 + 1):.0%}" if q == 50 else "") + "  ms")


if __name__ == "__main__":
    main()
