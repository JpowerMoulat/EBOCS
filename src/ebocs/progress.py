"""A one-line progress bar for Ebocs runs. When output goes to a file, it prints each phase once instead of redrawing."""
import shutil
import sys
import time

BAR_WIDTH = 20


def clock(seconds):  # 75 -> "1:15"
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


class ProgressBar:  # Pass `update` as search's `progress` and `log` as its `log`, so log lines print above the bar
    def __init__(self, max_price=None, stream=None):
        self.max_price = max_price
        self.stream = stream or sys.stdout
        self.live = self.stream.isatty()
        self.started = time.monotonic()
        self.label = None
        self.phase_started = self.started
        self.line = ""

    def update(self, p):  # Redraws the bar for a Progress
        if p.label != self.label:
            self.label = p.label
            self.phase_started = time.monotonic()
            if not self.live:
                print(f"{p.label} ...", file=self.stream, flush=True)
        if not self.live:
            return
        now = time.monotonic()
        filled = BAR_WIDTH * p.done // max(1, p.total)
        spend = f"${p.price:.2f}" + (f"/${self.max_price:.2f}" if self.max_price is not None else "")
        left = f", ~{clock((now - self.phase_started) * (p.total - p.done) / p.done)} left" if 0 < p.done < p.total else ""
        self.line = f"[{'#' * filled}{'.' * (BAR_WIDTH - filled)}] {p.done}/{p.total} | {spend} | {clock(now - self.started)}{left} | {p.calls} calls, {p.hits} cached | {p.label}"
        self._draw()

    def log(self, message):  # Prints a line above the bar
        if self.live:
            self.stream.write("\r\033[K")
        print(message, file=self.stream, flush=True)
        if self.live:
            self._draw()

    def close(self):  # Clears the bar
        if self.live:
            self.stream.write("\r\033[K")
            self.stream.flush()
        self.line = ""

    def _draw(self):  # Cut to the terminal's width, because a wrapped line cannot be redrawn in place
        width = shutil.get_terminal_size().columns
        self.stream.write("\r\033[K" + self.line[:width - 1])
        self.stream.flush()
