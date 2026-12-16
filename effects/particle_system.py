from typing import Optional, Tuple
import cv2
import numpy as np


class ParticleSystem:
    """Vectorized 2D particle engine that emits particles from a foreground mask.

    Stores particles in pre-allocated NumPy arrays for fast physics updates and
    rendering at 30 FPS (1280x720) without per-frame object allocation.
    """

    def __init__(
        self,
        max_particles: int = 1500,
        gravity: Tuple[float, float] = (0.0, -35.0),
        direction: Tuple[float, float] = (25.0, -60.0),
        turbulence: float = 90.0,
        drag: float = 0.98,
        mask_threshold: float = 0.5,
        sample_stride: int = 4,
    ):
        self.max_particles = int(max_particles)
        self.gravity = np.array(gravity, dtype=np.float32)
        self.direction = np.array(direction, dtype=np.float32)
        self.turbulence = float(turbulence)
        self.drag = float(drag)
        self.mask_threshold = float(mask_threshold)
        self.sample_stride = max(1, int(sample_stride))

        n = self.max_particles
        self.pos = np.zeros((n, 2), dtype=np.float32)
        self.origin = np.zeros((n, 2), dtype=np.float32)
        self.vel = np.zeros((n, 2), dtype=np.float32)
        self.age = np.zeros(n, dtype=np.float32)
        self.lifetime = np.ones(n, dtype=np.float32)
        self.size = np.ones(n, dtype=np.float32)
        self.rotation = np.zeros(n, dtype=np.float32)
        self.angular_vel = np.zeros(n, dtype=np.float32)
        self.color = np.zeros((n, 3), dtype=np.uint8)
        self.converging = np.zeros(n, dtype=bool)
        self.active_count = 0

        self._rng = np.random.default_rng()
        self._time = 0.0

    def clear(self) -> None:
        """Deactivate all particles."""
        self.active_count = 0

    def emit_from_mask(
        self,
        alpha: np.ndarray,
        frame: Optional[np.ndarray] = None,
        count: int = 40,
        speed_range: Tuple[float, float] = (30.0, 140.0),
        lifetime_range: Tuple[float, float] = (0.6, 1.5),
        size_range: Tuple[float, float] = (2.0, 6.0),
    ) -> int:
        """Spawn up to `count` particles from pixels where `alpha > mask_threshold`.

        Returns the number of particles actually spawned.
        """
        available = self.max_particles - self.active_count
        if available <= 0 or count <= 0:
            return 0

        spawn_n = min(count, available)

        # Downsample mask for fast candidate extraction
        s = self.sample_stride
        sub_alpha = alpha[::s, ::s]
        ys, xs = np.nonzero(sub_alpha > self.mask_threshold)
        if len(xs) == 0:
            return 0

        indices = self._rng.integers(0, len(xs), size=spawn_n)
        base_x = xs[indices] * s
        base_y = ys[indices] * s
        px = base_x.astype(np.float32)
        py = base_y.astype(np.float32)

        # Sub-stride jitter so particles don't align to a grid
        if s > 1:
            px += self._rng.uniform(0.0, float(s), size=spawn_n).astype(np.float32)
            py += self._rng.uniform(0.0, float(s), size=spawn_n).astype(np.float32)

        start = self.active_count
        end = start + spawn_n

        self.pos[start:end, 0] = px
        self.pos[start:end, 1] = py
        self.origin[start:end, 0] = px
        self.origin[start:end, 1] = py

        angles = self._rng.uniform(0.0, 2.0 * np.pi, size=spawn_n).astype(np.float32)
        speeds = self._rng.uniform(speed_range[0], speed_range[1], size=spawn_n).astype(np.float32)
        self.vel[start:end, 0] = np.cos(angles) * speeds + self.direction[0]
        self.vel[start:end, 1] = np.sin(angles) * speeds + self.direction[1]

        self.age[start:end] = 0.0
        self.lifetime[start:end] = self._rng.uniform(
            lifetime_range[0], lifetime_range[1], size=spawn_n
        ).astype(np.float32)
        self.size[start:end] = self._rng.uniform(
            size_range[0], size_range[1], size=spawn_n
        ).astype(np.float32)
        self.rotation[start:end] = self._rng.uniform(0.0, 360.0, size=spawn_n).astype(np.float32)
        self.angular_vel[start:end] = self._rng.uniform(-180.0, 180.0, size=spawn_n).astype(np.float32)

        if frame is not None:
            self.color[start:end] = frame[base_y, base_x]
        else:
            self.color[start:end] = (200, 200, 220)

        self.converging[start:end] = False
        self.active_count = end
        return spawn_n

    def emit_converging_from_mask(
        self,
        alpha: np.ndarray,
        frame: Optional[np.ndarray] = None,
        count: int = 400,
        spread: float = 220.0,
        lifetime_range: Tuple[float, float] = (0.7, 1.3),
        size_range: Tuple[float, float] = (2.0, 5.5),
    ) -> int:
        """Spawn particles scattered around `alpha` that converge onto silhouette targets."""
        available = self.max_particles - self.active_count
        if available <= 0 or count <= 0:
            return 0

        spawn_n = min(count, available)
        s = self.sample_stride
        sub_alpha = alpha[::s, ::s]
        ys, xs = np.nonzero(sub_alpha > self.mask_threshold)
        if len(xs) == 0:
            return 0

        indices = self._rng.integers(0, len(xs), size=spawn_n)
        base_x = xs[indices] * s
        base_y = ys[indices] * s
        tx = base_x.astype(np.float32)
        ty = base_y.astype(np.float32)

        angles = self._rng.uniform(0.0, 2.0 * np.pi, size=spawn_n).astype(np.float32)
        radii = self._rng.uniform(spread * 0.25, spread, size=spawn_n).astype(np.float32)
        px = tx + np.cos(angles) * radii
        py = ty + np.sin(angles) * radii

        start = self.active_count
        end = start + spawn_n

        self.pos[start:end, 0] = px
        self.pos[start:end, 1] = py
        self.origin[start:end, 0] = tx
        self.origin[start:end, 1] = ty
        self.vel[start:end] = 0.0

        self.age[start:end] = 0.0
        self.lifetime[start:end] = self._rng.uniform(
            lifetime_range[0], lifetime_range[1], size=spawn_n
        ).astype(np.float32)
        self.size[start:end] = self._rng.uniform(
            size_range[0], size_range[1], size=spawn_n
        ).astype(np.float32)
        self.rotation[start:end] = 0.0
        self.angular_vel[start:end] = 0.0

        if frame is not None:
            self.color[start:end] = frame[base_y, base_x]
        else:
            self.color[start:end] = (200, 200, 220)

        self.converging[start:end] = True
        self.active_count = end
        return spawn_n

    def update(self, dt: float) -> None:
        """Advance particle physics by `dt` seconds and compact expired particles."""
        if self.active_count == 0 or dt <= 0.0:
            return

        dt_f = float(dt)
        self._time += dt_f
        n = self.active_count

        self.age[:n] += dt_f
        alive = self.age[:n] < self.lifetime[:n]
        alive_count = int(np.count_nonzero(alive))

        if alive_count == 0:
            self.active_count = 0
            return

        if alive_count < n:
            self.pos[:alive_count] = self.pos[:n][alive]
            self.origin[:alive_count] = self.origin[:n][alive]
            self.vel[:alive_count] = self.vel[:n][alive]
            self.age[:alive_count] = self.age[:n][alive]
            self.lifetime[:alive_count] = self.lifetime[:n][alive]
            self.size[:alive_count] = self.size[:n][alive]
            self.rotation[:alive_count] = self.rotation[:n][alive]
            self.angular_vel[:alive_count] = self.angular_vel[:n][alive]
            self.color[:alive_count] = self.color[:n][alive]
            self.converging[:alive_count] = self.converging[:n][alive]
            self.active_count = alive_count
            n = alive_count

        conv = self.converging[:n]
        free = ~conv

        if np.any(free):
            self.vel[:n][free] += self.gravity * dt_f
            if self.turbulence > 0.0:
                phase_x = self.pos[:n, 1][free] * 0.02 + self._time * 3.0
                phase_y = self.pos[:n, 0][free] * 0.02 + self._time * 2.7
                self.vel[:n, 0][free] += np.sin(phase_x) * (self.turbulence * dt_f)
                self.vel[:n, 1][free] += np.cos(phase_y) * (self.turbulence * dt_f)

            if self.drag < 1.0:
                self.vel[:n][free] *= self.drag ** (dt_f * 30.0)

            self.pos[:n][free] += self.vel[:n][free] * dt_f
            self.rotation[:n][free] += self.angular_vel[:n][free] * dt_f

        if np.any(conv):
            # Steer converging particles smoothly toward their silhouette origin
            step = min(1.0, 5.5 * dt_f)
            delta = self.origin[:n][conv] - self.pos[:n][conv]
            self.pos[:n][conv] += delta * step

    def render(self, target: np.ndarray) -> np.ndarray:
        """Render active particles onto `target` (BGR uint8) in-place."""
        n = self.active_count
        if n == 0:
            return target

        h, w = target.shape[:2]
        life_ratio = np.clip(1.0 - (self.age[:n] / self.lifetime[:n]), 0.0, 1.0)
        radii = np.maximum(1, (self.size[:n] * life_ratio).astype(np.int32))
        xs = self.pos[:n, 0].astype(np.int32)
        ys = self.pos[:n, 1].astype(np.int32)

        in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs = xs[in_bounds]
        ys = ys[in_bounds]
        radii = radii[in_bounds]
        colors = self.color[:n][in_bounds]

        for x, y, r, col in zip(xs.tolist(), ys.tolist(), radii.tolist(), colors.tolist()):
            cv2.circle(target, (x, y), r, col, -1, lineType=cv2.LINE_AA)

        return target

    def overlay(
        self,
        composite: np.ndarray,
        fg_frame: np.ndarray,
        eff_alpha: np.ndarray,
    ) -> np.ndarray:
        """Overlay hook compatible with `ForegroundRenderer.render(..., overlay=...)`."""
        return self.render(composite)
