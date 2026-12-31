"""Incremental equivalent of the first-traversal panorama composition."""
import numpy as np


class IncrementalPanorama:
    def __init__(self, first):
        self.first = first.copy()
        self.height, self.width = first.shape[:2]
        self.origin = 0
        self.canvas = np.zeros((self.height+1, self.width, 3), np.uint8)
        self.weights = np.zeros(self.height+1, np.float32)
        self.minimum = self.maximum = self.extent = 0.
        self.committed = self.committed_weights = None
        self.dirty = np.zeros(len(self.canvas), dtype=bool)
        self.endpoint = 0

    def add(self, frame, shift, index):
        minimum, maximum = min(self.minimum, shift), max(self.maximum, shift)
        low = min(0, int(np.floor(-maximum)))
        high = max(self.height, int(np.ceil(self.height-minimum))+1)
        limit = min(100000, 60_000_000//self.width)
        if high-low > limit:
            raise ValueError("Scan is too long to compose safely. Finish the scan.")
        self.minimum, self.maximum = minimum, maximum
        if low < self.origin or high > self.origin+len(self.canvas):
            old_high = self.origin+len(self.canvas)
            padding = min(max(128, len(self.canvas)//2), limit-(high-low))
            new_low = low-padding if low < self.origin else self.origin
            new_high = high+padding if high > old_high else old_high
            # Near the limit, drop unused padding before allocating more.
            if new_high-new_low > limit:
                new_low, new_high = low, high
            old_start, old_stop = max(new_low, self.origin), min(new_high, old_high)
            source = slice(old_start-self.origin, old_stop-self.origin)
            target = slice(old_start-new_low, old_stop-new_low)
            canvas = np.zeros((new_high-new_low, self.width, 3), np.uint8)
            weights = np.zeros(new_high-new_low, np.float32)
            dirty = np.zeros(new_high-new_low, dtype=bool)
            canvas[target], weights[target], dirty[target] = self.canvas[source], self.weights[source], self.dirty[source]
            if self.committed is not None:
                committed = np.zeros_like(canvas)
                committed_weights = np.zeros_like(weights)
                committed[target] = self.committed[source]
                committed_weights[target] = self.committed_weights[source]
                self.committed, self.committed_weights = committed, committed_weights
            self.canvas, self.weights, self.origin = canvas, weights, new_low
            self.dirty = dirty
        center = self.height//2
        radius = max(30, round(self.height*.112))
        ys = np.arange(max(0, center-radius), min(self.height, center+radius+1))
        target = ys-round(shift)-self.origin
        quality = 1.-np.abs(ys-center)/(radius+1)
        choose = quality > self.weights[target]
        rows = target[choose]
        self.canvas[rows] = frame[ys[choose]]
        self.weights[rows] = quality[choose]
        self.dirty[rows] = True
        if abs(shift) > self.extent:
            self.extent = abs(shift)
            self.endpoint = index
            if self.committed is None:
                self.committed = np.zeros_like(self.canvas)
                self.committed_weights = np.zeros_like(self.weights)
            # Preserve first-traversal pixels during a return pass. If a new
            # furthest point is reached, commit only rows changed since it.
            changed = np.flatnonzero(self.dirty)
            self.committed[changed] = self.canvas[changed]
            self.committed_weights[changed] = self.weights[changed]
            self.dirty[changed] = False
            self.committed_low, self.committed_high = low, high
            self.end_shift, self.end_frame = shift, frame.copy()

    def snapshot(self):
        """Render the first pass and count untouched rows within its image span."""
        if self.extent < self.height*.12 or self.committed is None:
            image = np.zeros((self.height+1, self.width, 3), np.uint8)
            image[:self.height] = self.first
            return image, 0, 0
        span = slice(self.committed_low-self.origin, self.committed_high-self.origin)
        image = self.committed[span].copy()
        covered = self.committed_weights[span] > 0
        low, shift = self.committed_low, self.end_shift
        center = self.height//2
        ys = np.arange(center, self.height) if shift > 0 else np.arange(0, center)
        image[ys-low] = self.first[ys]
        covered[ys-low] = True
        ys = np.arange(0, center) if shift > 0 else np.arange(center, self.height)
        offset = -round(shift)
        target = ys+offset-low
        uncovered = ~covered[target]
        image[target[uncovered]] = self.end_frame[ys[uncovered]]
        covered[target] = True
        # Include the expected scan span and any written rows beyond it,
        # without treating the canvas's rounding padding as a gap.
        start = min(min(0, offset)-low, int(covered.argmax()))
        stop = max(self.height+max(0, offset)-low, len(covered)-int(covered[::-1].argmax()))
        uncovered_rows = int(np.count_nonzero(~covered[start:stop]))
        return image, self.endpoint, uncovered_rows
