"""Itachi-style crow transition: the body unravels into a flock of crows.

How it works (vanish; "appear" is the exact reverse in time)
-----------------------------------------------------------
1. A *dissolve field* is built over the body (radial-from-core + top bias +
   smooth noise). A sweep front moves through that field over time.
2. Pixels near the front darken into ink and then drop out of the alpha matte.
3. Crows are spawned exactly where the body just disappeared
   (spawn weight = alpha_before - alpha_after), so every missing piece of body
   visibly "becomes" a crow.
4. Crows burst outward from the body core, then are steered by a shared
   vortex + curl-noise flow field toward a common exit direction, so they move
   as a flock instead of as independent confetti.
5. Sharingan state (intensity / spin / floating) comes from the same timeline,
   see `CrowEffect.eye_state()`; the eyes are the last thing to vanish.

Typical usage with the existing modules
---------------------------------------
    crow = CrowEffect()
    controller = EffectController(vanish_duration=3.2, appear_duration=3.2)

    # trigger
    controller.trigger_vanish(); crow.start(3.2)                  # vanish
    controller.trigger_appear(); crow.start(3.2, reverse=True)    # appear

    # every frame
    eyes.detect_eyes(frame)                  # on the CAMERA frame
    crow.update(dt, alpha)
    if crow.is_active:
        _, out, _ = crow.render_scene(frame, alpha, background)
        s = crow.eye_state()
        out = eyes.apply(out, s.intensity, s.rotation_deg, detect=False,
                         floating=s.floating, glow=s.glow, inplace=True)
    else:
        ... normal ForegroundRenderer path ...

`render_scene` uses ForegroundRenderer internally via its `transform` and
`overlay` hooks (`CrowEffect.transform` / `CrowEffect.overlay`), which you can
also pass to your own `ForegroundRenderer.render(...)` call.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
import cv2
import numpy as np

try:  # optional: reuse the project's easing curves
    from transitions import smoothstep as _default_easing
except ImportError:  # pragma: no cover

    def _default_easing(t: float) -> float:
        t = max(0.0, min(1.0, float(t)))
        return t * t * (3.0 - 2.0 * t)


# Support both package imports (effects.crow_effect) and direct execution.
try:
    from .foreground_renderer import ForegroundRenderer
except ImportError:  # pragma: no cover
    try:
        from effects.foreground_renderer import ForegroundRenderer
    except ImportError:  # pragma: no cover
        try:
            from foreground_renderer import ForegroundRenderer
        except ImportError:
            ForegroundRenderer = None  # type: ignore


DEFAULT_CROW_SHEET = Path("assets/crows/itachi_crow_sheet.png")

_STRIDE = 4  # working resolution divisor for field / gate / spawn maps
_FEATHER = 0.22  # softness of the dissolve front (in normalised field units)
_INK_BAND = 0.35  # how far ahead of the front the body darkens
_LEAD_SECONDS = 0.7  # appear: crows start flying this long before pixels return
_DEPTHS = np.array([0.6, 0.9, 1.2, 1.8], dtype=np.float32)
_DEPTH_P = np.array([0.25, 0.40, 0.25, 0.10])


@lru_cache(maxsize=4)
def load_crow_sprites(
    sheet_path: str = str(DEFAULT_CROW_SHEET),
) -> Tuple[np.ndarray, ...]:
    """Extract the five separate RGBA crow poses from the sprite sheet."""
    sheet = cv2.imread(sheet_path, cv2.IMREAD_UNCHANGED)
    if sheet is None or sheet.ndim != 3 or sheet.shape[2] != 4:
        raise RuntimeError(f"Crow sprite sheet unavailable or invalid RGBA: {sheet_path}")

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (sheet[:, :, 3] > 30).astype(np.uint8),
        8,
    )
    birds = sorted(
        (idx for idx in range(1, count) if stats[idx, cv2.CC_STAT_AREA] > 5000),
        key=lambda idx: stats[idx, cv2.CC_STAT_LEFT],
    )
    if len(birds) != 5:
        raise RuntimeError(f"Expected 5 crow poses in {sheet_path}, found {len(birds)}")

    sprites = []
    for idx in birds:
        x, y, width, height, _ = (int(v) for v in stats[idx])
        left, top = max(0, x - 10), max(0, y - 10)
        right = min(sheet.shape[1], x + width + 10)
        bottom = min(sheet.shape[0], y + height + 10)
        crop = sheet[top:bottom, left:right].copy()
        crop[labels[top:bottom, left:right] != idx] = 0

        factor = min(168.0 / crop.shape[1], 120.0 / crop.shape[0])
        scaled = cv2.resize(
            crop,
            (max(1, round(crop.shape[1] * factor)), max(1, round(crop.shape[0] * factor))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.zeros((128, 176, 4), dtype=np.uint8)
        px = (176 - scaled.shape[1]) // 2
        py = (128 - scaled.shape[0]) // 2
        canvas[py : py + scaled.shape[0], px : px + scaled.shape[1]] = scaled
        sprites.append(canvas)

    return tuple(sprites)


def _sm(x):
    """Vectorised smoothstep (also fine for scalars)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class EyeState:
    """Sharingan parameters for the current moment of the transition."""

    intensity: float  # 0..1 overall visibility
    rotation_deg: float  # accumulated spin angle
    floating: float  # 0 = clipped to eyelids, 1 = free-floating glowing disk
    glow: float  # 0..1 red bloom strength


class CrowEffect:
    """Body-to-crows transition with front-driven spawning and flock steering."""

    _VEC2 = ("pos", "vel", "target", "offset")
    _VEC1 = (
        "age", "life", "width", "depth", "phase", "flap",
        "swirl_dir", "steer_k", "speed", "seed", "curl",
    )

    def __init__(
        self,
        sprite_path: str = str(DEFAULT_CROW_SHEET),
        seed: Optional[int] = None,
        max_crows: int = 360,
        crow_total: int = 260,
        exit_direction: Tuple[float, float] = (0.45, -1.0),
        sprites_face_right: bool = True,
        flap_hz_range: Tuple[float, float] = (6.0, 10.0),
        easing: Optional[Callable[[float], float]] = None,
    ):
        self.sprites = load_crow_sprites(str(sprite_path))
        self._rng = np.random.default_rng(seed)

        self.max_crows = int(max_crows)
        self.crow_total = int(crow_total)  # crows emitted across a full vanish
        self.sprites_face_right = bool(sprites_face_right)
        self.flap_hz_range = flap_hz_range
        self.easing = easing or _default_easing

        ex = np.array(exit_direction, dtype=np.float32)
        self.exit_dir = ex / max(float(np.hypot(*ex)), 1e-6)

        n = self.max_crows
        for name in self._VEC2:
            setattr(self, name, np.zeros((n, 2), dtype=np.float32))
        for name in self._VEC1:
            setattr(self, name, np.zeros(n, dtype=np.float32))
        self.appear = np.zeros(n, dtype=bool)
        self.n = 0

        self.total_duration = 3.2
        self.elapsed = 0.0
        self.appearing = False
        self._active = False
        self._clock = 0.0
        self._sf = 1.0

        # body / dissolve state
        self._grid_shape: Optional[Tuple[int, int]] = None
        self._xx = self._yy = self._noise = None
        self._ref: Optional[Tuple[float, float, float, float, float]] = None
        self._center_px = np.zeros(2, dtype=np.float32)
        self._mass_ref: Optional[float] = None
        self._prev_gate: Optional[np.ndarray] = None
        self._gate_small: Optional[np.ndarray] = None
        self._ink_small: Optional[np.ndarray] = None
        self._budget = 0.0
        self._eye_angle = 0.0

        self._ink_buf: Optional[np.ndarray] = None
        self._fac3: Optional[np.ndarray] = None
        self._renderer = None

        self._sprite_cache: Dict[Tuple[int, int, bool], np.ndarray] = {}
        self._rot_cache: Dict[Tuple[int, int, int, bool], Tuple[np.ndarray, ...]] = {}

    # ------------------------------------------------------------------ state
    @property
    def is_active(self) -> bool:
        """True while the timeline runs OR crows are still flying."""
        return self._active or self.n > 0

    @property
    def timeline_active(self) -> bool:
        return self._active

    @property
    def progress(self) -> float:
        if self.total_duration <= 0.0:
            return 1.0
        return max(0.0, min(1.0, self.elapsed / self.total_duration))

    def clear(self) -> None:
        self.n = 0
        self.elapsed = 0.0
        self._active = False
        self.appearing = False
        self._budget = 0.0
        self._gate_small = None
        self._ink_small = None
        self._prev_gate = None
        self._mass_ref = None
        self._ref = None

    def start(self, total_duration: float = 3.2, reverse: bool = False) -> None:
        """Start a vanish (`reverse=False`) or appear (`reverse=True`) effect."""
        self.clear()
        self.total_duration = max(0.4, float(total_duration))
        self.appearing = bool(reverse)
        self._active = True
        self._eye_angle = 0.0

    # --------------------------------------------------------------- timeline
    def _dissolve_t(self, p: float) -> float:
        """0 = body fully present, 1 = body fully gone."""
        if self.appearing:
            win = max(0.0, min(1.0, (p - 0.04) / 0.62))
            return 1.0 - float(self.easing(win))
        win = max(0.0, min(1.0, (p - 0.26) / 0.58))
        return float(self.easing(win))

    def eye_state(self) -> EyeState:
        """Sharingan parameters. Eyes ramp in first and vanish last."""
        if not self._active:
            return EyeState(0.0, self._eye_angle, 0.0, 0.0)
        p = self.progress
        if self.appearing:
            intensity = _sm(p / 0.06) * (1.0 - _sm((p - 0.72) / 0.20))
            floating = 1.0 - _sm((p - 0.50) / 0.20)
            glow = intensity * (0.5 + 0.5 * (1.0 - _sm(p / 0.7)))
        else:
            intensity = _sm(p / 0.22) * (1.0 - _sm((p - 0.86) / 0.12))
            floating = _sm((p - 0.40) / 0.20)
            glow = intensity * (0.35 + 0.65 * _sm(p / 0.5))
        return EyeState(float(intensity), float(self._eye_angle), float(floating), float(glow))

    def _advance_eyes(self, p: float, dt: float) -> None:
        if self.appearing:
            speed = 150.0 + 1150.0 * (1.0 - float(_sm(p / 0.8)))
        else:
            speed = 200.0 + 1100.0 * float(_sm(p / 0.55))
        self._eye_angle = (self._eye_angle + speed * dt) % 360.0

    # ------------------------------------------------------------- body field
    def _ensure_grid(self, hs: int, ws: int) -> None:
        if self._grid_shape == (hs, ws):
            return
        self._grid_shape = (hs, ws)
        self._xx, self._yy = np.meshgrid(
            np.arange(ws, dtype=np.float32), np.arange(hs, dtype=np.float32)
        )
        rng = self._rng
        octaves = ((14, 0.50), (6, 0.30), (2.5, 0.20))
        field = np.zeros((hs, ws), dtype=np.float32)
        for div, weight in octaves:
            small = rng.random((max(3, int(hs / div)), max(3, int(ws / div)))).astype(np.float32)
            field += weight * cv2.resize(small, (ws, hs), interpolation=cv2.INTER_CUBIC)
        field = cv2.GaussianBlur(field, (3, 3), 0.8)
        lo, hi = float(field.min()), float(field.max())
        self._noise = ((field - lo) / max(hi - lo, 1e-6)).astype(np.float32)

    @staticmethod
    def _cutoff(t: float) -> float:
        return -_FEATHER + t * (1.0 + _FEATHER)

    @staticmethod
    def _gate(field: np.ndarray, cutoff: float) -> np.ndarray:
        x = np.clip((field - cutoff) * (1.0 / _FEATHER), 0.0, 1.0)
        return (x * x * (3.0 - 2.0 * x)).astype(np.float32)

    def _update_body(self, alpha: np.ndarray, p: float) -> None:
        s = _STRIDE
        h, w = alpha.shape[:2]
        self._sf = min(w / 960.0, h / 540.0)
        a_s = alpha[::s, ::s]
        hs, ws = a_s.shape[:2]
        self._ensure_grid(hs, ws)

        mask = a_s > 0.5
        count = int(np.count_nonzero(mask))
        has_body = count >= 20

        # --- reference frame of the body (centroid, radius, field range), EMA-smoothed
        if has_body:
            ys, xs = np.nonzero(mask)
            cx, cy = float(xs.mean()), float(ys.mean())
            r = max(8.0, float(np.percentile(np.hypot(xs - cx, ys - cy), 95)))
        elif self._ref is not None:
            cx, cy, r = self._ref[:3]
        else:
            cx, cy, r = ws / 2.0, hs / 2.0, min(hs, ws) / 3.0

        if self._ref is not None and has_body:
            k = 0.25
            cx = self._ref[0] + (cx - self._ref[0]) * k
            cy = self._ref[1] + (cy - self._ref[1]) * k
            r = self._ref[2] + (r - self._ref[2]) * k

        raw = (
            0.52 * np.clip(np.hypot(self._xx - cx, self._yy - cy) / r, 0.0, 1.0)
            + 0.36 * self._noise
            + 0.12 * np.clip((self._yy - (cy - r)) / (2.0 * r), 0.0, 1.0)
        )
        if has_body:
            lo, hi = (float(v) for v in np.percentile(raw[mask], (2, 98)))
        else:
            lo, hi = (self._ref[3], self._ref[4]) if self._ref else (0.0, 1.0)
        if self._ref is not None and has_body:
            lo = self._ref[3] + (lo - self._ref[3]) * 0.25
            hi = self._ref[4] + (hi - self._ref[4]) * 0.25
        self._ref = (cx, cy, r, lo, hi)
        self._center_px = np.array([cx * s + s / 2.0, cy * s + s / 2.0], dtype=np.float32)

        field = np.clip((raw - lo) / max(hi - lo, 1e-3), 0.0, 1.0)

        # --- visible gate + ink darkening
        t_vis = self._dissolve_t(p)
        cutoff = self._cutoff(t_vis)
        gate_vis = self._gate(field, cutoff)
        band = np.clip(1.0 - (field - cutoff) / _INK_BAND, 0.0, 1.0)
        band *= float(_sm(t_vis / 0.05)) * float(_sm((1.0 - t_vis) / 0.05) * 0.0 + 1.0)
        if self.appearing:
            pre = 0.45 * (1.0 - float(_sm((p - 0.70) / 0.22)))
        else:
            pre = 0.45 * float(_sm((p - 0.10) / 0.18))
        self._gate_small = gate_vis
        self._ink_small = np.clip(np.maximum(band * 0.9, pre), 0.0, 0.92).astype(np.float32)

        # --- spawn crows where the body just disappeared (or is about to appear)
        if has_body and self._mass_ref is None:
            self._mass_ref = float(count)

        if self.appearing:
            lead_p = _LEAD_SECONDS / self.total_duration
            g_sp = self._gate(field, self._cutoff(self._dissolve_t(min(1.0, p + lead_p))))
            prev = self._prev_gate if self._prev_gate is not None else np.zeros_like(g_sp)
            front = g_sp - prev
        else:
            g_sp = gate_vis
            prev = self._prev_gate if self._prev_gate is not None else np.ones_like(g_sp)
            front = prev - g_sp
        self._prev_gate = g_sp

        if not (self._active and has_body and self._mass_ref):
            return
        weights = np.maximum(front, 0.0) * mask
        total = float(weights.sum())
        if total <= 0.0:
            return
        self._budget = min(self._budget + self.crow_total * total / self._mass_ref, 60.0)
        n_new = min(int(self._budget), self.max_crows - self.n)
        if n_new <= 0:
            return
        flat = weights.ravel()
        idx = np.flatnonzero(flat > 1e-4)
        if len(idx) == 0:
            return
        probs = flat[idx]
        probs = probs / probs.sum()
        chosen = self._rng.choice(idx, size=n_new, p=probs)
        cy_i, cx_i = np.divmod(chosen, ws)
        px = cx_i * s + self._rng.uniform(0.0, s, n_new)
        py = cy_i * s + self._rng.uniform(0.0, s, n_new)
        self._spawn(px, py, self.appearing)
        self._budget -= n_new

    # ----------------------------------------------------------------- crows
    def _spawn(self, px: np.ndarray, py: np.ndarray, appear: bool) -> None:
        n = len(px)
        if n == 0:
            return
        a, b = self.n, self.n + n
        rng, sf = self._rng, self._sf

        depth = rng.choice(_DEPTHS, size=n, p=_DEPTH_P).astype(np.float32)
        target = np.stack([px, py], axis=1).astype(np.float32)
        swirl_dir = np.where(rng.random(n) < 0.72, 1.0, -1.0)

        self.target[a:b] = target
        self.depth[a:b] = depth
        self.width[a:b] = rng.uniform(22.0, 56.0, n) * depth * sf
        self.phase[a:b] = rng.random(n)
        self.flap[a:b] = rng.uniform(*self.flap_hz_range, n)
        self.seed[a:b] = rng.random(n)
        self.age[a:b] = 0.0
        self.swirl_dir[a:b] = swirl_dir
        self.speed[a:b] = (0.75 + 0.35 * depth) * rng.uniform(0.85, 1.15, n)
        self.appear[a:b] = appear

        if appear:
            # Crows come back along the path the vanishing flock left on.
            base = math.atan2(float(self.exit_dir[1]), float(self.exit_dir[0]))
            ang = base + rng.uniform(-1.2, 1.2, n)
            dist = rng.uniform(320.0, 640.0, n) * sf
            off = np.stack([np.cos(ang) * dist, np.sin(ang) * dist], axis=1)
            self.life[a:b] = rng.uniform(0.9, 1.15, n) * _LEAD_SECONDS
            self.offset[a:b] = off
            self.pos[a:b] = target + off
            self.vel[a:b] = 0.0
            self.curl[a:b] = rng.uniform(0.12, 0.32, n) * swirl_dir
            self.steer_k[a:b] = 0.0
        else:
            rel = target - self._center_px
            dist = np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1.0)[:, None]
            radial = rel / dist
            burst = (300.0 * sf) * self.speed[a:b] * rng.uniform(0.5, 1.2, n)
            self.life[a:b] = rng.uniform(1.0, 1.7, n)
            self.offset[a:b] = 0.0
            self.pos[a:b] = target
            self.vel[a:b] = radial * burst[:, None] + rng.normal(0.0, 25.0 * sf, (n, 2))
            self.curl[a:b] = 0.0
            self.steer_k[a:b] = rng.uniform(2.5, 5.0, n)
        self.n = b

    def _compact(self, alive: np.ndarray, n: int) -> int:
        k = int(np.count_nonzero(alive))
        if k == n:
            return n
        for name in self._VEC2 + self._VEC1 + ("appear",):
            arr = getattr(self, name)
            arr[:k] = arr[:n][alive]
        self.n = k
        return k

    def _step_crows(self, dt: float) -> None:
        n = self.n
        if n == 0 or dt <= 0.0:
            return
        self.age[:n] += dt
        n = self._compact(self.age[:n] < self.life[:n], n)
        if n == 0:
            return
        sf = self._sf
        ap = self.appear[:n]

        # ---- vanishing crows: steered by burst + vortex + exit + curl flow
        vn = np.flatnonzero(~ap)
        if len(vn):
            pos, vel = self.pos[vn], self.vel[vn]
            age, life = self.age[vn], self.life[vn]
            speed, seed = self.speed[vn], self.seed[vn]
            a = age / life

            rel = pos - self._center_px
            dist = np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1.0)[:, None]
            radial = rel / dist
            tang = np.stack([-radial[:, 1], radial[:, 0]], axis=1) * self.swirl_dir[vn][:, None]

            burst_w = 1.0 - _sm(age / 0.40)
            swirl_w = _sm(age / 0.20) * (1.0 - 0.55 * a)
            exit_w = _sm((age - 0.15) / 0.70)

            t = self._clock
            ph = seed * 6.2832
            flow = np.stack(
                [
                    np.sin(pos[:, 1] * 0.012 + t * 2.1 + ph) + np.cos(pos[:, 0] * 0.008 - t * 1.3),
                    np.cos(pos[:, 0] * 0.011 + t * 1.7 + ph) - np.sin(pos[:, 1] * 0.009 + t * 2.3),
                ],
                axis=1,
            ) * (140.0 * sf)

            desired = (
                radial * (300.0 * sf * speed * burst_w)[:, None]
                + tang * (380.0 * sf * speed * swirl_w)[:, None]
                + self.exit_dir[None, :] * (560.0 * sf * speed * exit_w)[:, None]
                + flow
            )
            gain = np.clip(self.steer_k[vn] * dt, 0.0, 1.0)[:, None]
            vel = vel + (desired - vel) * gain
            self.vel[vn] = vel
            self.pos[vn] = pos + vel * dt

        # ---- appearing crows: curved fly-in that decelerates onto the target
        an = np.flatnonzero(ap)
        if len(an):
            a = np.clip(self.age[an] / self.life[an], 0.0, 1.0)
            e = 1.0 - (1.0 - a) ** 2.2
            off = self.offset[an]
            perp = np.stack([-off[:, 1], off[:, 0]], axis=1)
            bend = (self.curl[an] * np.sin(math.pi * a) * (1.0 - a))[:, None]
            new_pos = self.target[an] + off * (1.0 - e)[:, None] + perp * bend
            self.vel[an] = (new_pos - self.pos[an]) / dt
            self.pos[an] = new_pos

    # ----------------------------------------------------------------- update
    def update(
        self,
        dt: float,
        alpha: Optional[np.ndarray] = None,
        progress: Optional[float] = None,
    ) -> None:
        """Advance the effect.

        `alpha` is the person's matte (float32 0..1). Pass `progress` (0..1) to
        drive the timeline externally (e.g. from EffectController) instead of
        using the internal clock.
        """
        if not self.is_active:
            return
        dt = min(max(float(dt), 0.0), 0.1)
        self._clock += dt

        if self._active:
            if progress is None:
                self.elapsed += dt
            else:
                self.elapsed = max(0.0, min(1.0, float(progress))) * self.total_duration
            p = self.progress
            self._advance_eyes(p, dt)
            if alpha is not None:
                self._update_body(alpha, p)
            if p >= 1.0:
                self._active = False

        self._step_crows(dt)

    # ----------------------------------------------------- renderer integration
    def transform(self, frame: np.ndarray, alpha: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """`ForegroundRenderer` transform hook: darken to ink + apply dissolve gate."""
        if self._gate_small is None or self._ink_small is None:
            return frame, alpha
        h, w = alpha.shape[:2]
        gate = cv2.resize(self._gate_small, (w, h), interpolation=cv2.INTER_LINEAR)
        out_alpha = np.ascontiguousarray(alpha * gate, dtype=np.float32)

        if float(self._ink_small.max()) > 0.01:
            if self._ink_buf is None or self._ink_buf.shape[:2] != (h, w):
                self._ink_buf = np.empty((h, w, 3), dtype=np.uint8)
                self._fac3 = np.empty((h, w, 3), dtype=np.float32)
            factor = cv2.resize(1.0 - self._ink_small, (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.merge((factor, factor, factor), self._fac3)
            cv2.multiply(frame, self._fac3, dst=self._ink_buf, dtype=cv2.CV_8U)
            return self._ink_buf, out_alpha
        return frame, out_alpha

    def overlay(
        self,
        composite: np.ndarray,
        fg_frame: np.ndarray,
        eff_alpha: np.ndarray,
    ) -> np.ndarray:
        """`ForegroundRenderer` overlay hook: draw the flock (far crows hide behind the body)."""
        self.render_crows(composite, occluder=eff_alpha)
        return composite

    def render_scene(
        self,
        frame: np.ndarray,
        alpha: np.ndarray,
        background: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Backwards-compatible: returns (foreground, composite, effective_alpha)."""
        if ForegroundRenderer is None:
            raise RuntimeError("foreground_renderer.py must be importable to use render_scene")
        if self._renderer is None:
            self._renderer = ForegroundRenderer()
        res = self._renderer.render(
            frame,
            alpha,
            background,
            opacity=1.0,
            transform=self.transform,
            overlay=self.overlay,
        )
        return res.foreground, res.composite, res.effective_alpha

    # ---------------------------------------------------------------- drawing
    def _get_entry(self, pose: int, width: int, bucket: int, flip: bool):
        key = (pose, width, bucket, flip)
        cached = self._rot_cache.get(key)
        if cached is not None:
            return cached

        skey = (pose, width, flip)
        sprite = self._sprite_cache.get(skey)
        if sprite is None:
            base = self.sprites[pose]
            if flip:
                base = cv2.flip(base, 1)
            height = max(6, round(width * 128 / 176))
            sprite = cv2.resize(
                base,
                (width, height),
                interpolation=cv2.INTER_AREA if width < 176 else cv2.INTER_LINEAR,
            )
            self._sprite_cache[skey] = sprite

        sh, sw = sprite.shape[:2]
        pad = max(6, int(max(sw, sh) * 0.25))
        mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), bucket, 1.0)
        mat[:, 2] += pad
        rotated = cv2.warpAffine(
            sprite, mat, (sw + 2 * pad, sh + 2 * pad),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
        )
        nz_y, nz_x = np.nonzero(rotated[:, :, 3] > 2)
        if len(nz_y) == 0:
            return None
        tight = rotated[nz_y.min() : nz_y.max() + 1, nz_x.min() : nz_x.max() + 1]

        a16 = tight[:, :, 3:4].astype(np.uint16)
        entry = (
            tight[:, :, :3].astype(np.uint16) * a16,  # premultiplied colour
            255 - a16,
            a16,
        )
        if len(self._rot_cache) > 2500:
            self._rot_cache.clear()
        self._rot_cache[key] = entry
        return entry

    @staticmethod
    def _blit(frame, entry, cx, cy, fade, occluder) -> None:
        premult, inv_a, a16 = entry
        sh, sw = premult.shape[:2]
        h, w = frame.shape[:2]
        x, y = int(round(cx - sw / 2.0)), int(round(cy - sh / 2.0))
        x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
        if x1 >= x2 or y1 >= y2:
            return
        sx1, sy1, sx2, sy2 = x1 - x, y1 - y, x2 - x, y2 - y
        dest = frame[y1:y2, x1:x2]

        occ = None
        if occluder is not None:
            occ = occluder[y1:y2, x1:x2]
            if float(occ.max()) < 0.02:
                occ = None

        if fade >= 0.99 and occ is None:
            dest[:] = (
                (dest.astype(np.uint16) * inv_a[sy1:sy2, sx1:sx2] + premult[sy1:sy2, sx1:sx2]) >> 8
            ).astype(np.uint8)
            return

        # uint32 here: premultiplied colour * fade overflows uint16
        if occ is None:
            fm = int(fade * 256.0)
        else:
            fm = ((1.0 - occ) * (fade * 256.0)).astype(np.uint32)[:, :, None]
        a = (a16[sy1:sy2, sx1:sx2].astype(np.uint32) * fm) >> 8
        pre = (premult[sy1:sy2, sx1:sx2].astype(np.uint32) * fm) >> 8
        dest[:] = ((dest.astype(np.uint32) * (255 - a) + pre) >> 8).astype(np.uint8)

    def render_crows(self, target: np.ndarray, occluder: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw all crows onto `target` (BGR uint8, in place).

        Far crows (depth < 0.85) are masked by `occluder` (the body alpha) so
        they fly *behind* the person; near crows always draw on top.
        """
        n = self.n
        if n == 0:
            return target
        h, w = target.shape[:2]
        self._sf = min(w / 960.0, h / 540.0)

        order = np.argsort(self.depth[:n], kind="stable")
        pos = self.pos[:n][order].tolist()
        vel = self.vel[:n][order].tolist()
        age = self.age[:n][order].tolist()
        life = self.life[:n][order].tolist()
        width = self.width[:n][order].tolist()
        depth = self.depth[:n][order].tolist()
        phase = self.phase[:n][order].tolist()
        flap = self.flap[:n][order].tolist()
        appear = self.appear[:n][order].tolist()

        for i in range(n):
            a, l, d = age[i], life[i], depth[i]
            vx, vy = vel[i]
            t = a / l
            if appear[i]:
                remain = (l - a) / 0.20
                fade = max(0.0, min(1.0, a / 0.12, remain))
                scale = 0.55 + 0.45 * max(0.0, min(1.0, remain))
            else:
                fade = max(0.0, min(1.0, a / 0.12, (l - a) / 0.25))
                scale = 0.35 + 0.65 * min(1.0, a / 0.20)
            if fade <= 0.0:
                continue
            depth_scale = 1.0 + 0.30 * t if d > 1.1 else (1.0 - 0.25 * t if d < 0.8 else 1.0)
            wpx = width[i] * scale * depth_scale
            wq = max(10, int(round(wpx / 6.0)) * 6)

            speed = math.hypot(vx, vy)
            sign = 1.0 if vx >= 0.0 else -1.0
            flip = (sign < 0.0) if self.sprites_face_right else (sign > 0.0)
            ang = sign * math.degrees(math.atan2(-vy, abs(vx) + 1e-3)) * 0.6
            ang *= min(1.0, speed / 40.0)
            ang = max(-55.0, min(55.0, ang))
            bucket = int(round(ang / 10.0)) * 10
            pose = int((a * flap[i] + phase[i]) * 5.0) % 5

            entry = self._get_entry(pose, wq, bucket, flip)
            if entry is None:
                continue
            occ = occluder if d < 0.85 else None
            cx, cy = pos[i]

            # motion ghosts for big, fast, near crows
            if d >= 1.15 and speed > 220.0 and fade > 0.5:
                for lag, gf in ((0.07, 0.18), (0.035, 0.35)):
                    self._blit(target, entry, cx - vx * lag, cy - vy * lag, fade * gf, occ)
            self._blit(target, entry, cx, cy, fade, occ)
        return target