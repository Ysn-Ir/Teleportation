import cv2
import numpy as np
import time
import tkinter as tk

from tkinter import filedialog

from vision.background_capture import BackgroundCapture
from camera.camera_worker import CameraWorker

from effects import (
    CrowEffect,
    EffectController,
    EffectState,
    ForegroundRenderer,
    SharinganEyeOverlay,
    smoothstep,
)

from gestures.gesture_stabilizer import GestureTrigger
from vision.hand_tracking_worker import HandTrackingWorker
from vision.rvm_worker import RVMWorker
from vision.mask_processor import MaskProcessor


# ============================================================
# Background image selection
# ============================================================

def select_background():

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:
        path = filedialog.askopenfilename(
            title="Select Background Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
    finally:
        root.destroy()

    if not path:
        print("[Background] Selection cancelled.")
        return None

    image = cv2.imread(path)

    if image is None:
        print("[Background] Failed to load image.")
        return None

    image = cv2.resize(
        image,
        (1280, 720),
        interpolation=cv2.INTER_LINEAR
    )

    print(f"[Background] Loaded: {path}")

    return image


# ============================================================
# Keyboard input
# ============================================================

def _poll_key():

    key = cv2.pollKey() if hasattr(cv2, "pollKey") else cv2.waitKey(1)

    if key == -1:
        return -1

    return key & 0xFF


def _handle_key(
    key_code,
    effect_controller,
    particle_system=None,
    gesture_trigger=None,
    crow_effect=None,
    background_manager=None,
):

    if key_code == -1:
        return False

    # --------------------------------------------------------
    # Exit
    # --------------------------------------------------------

    if key_code in (ord("q"), ord("Q")):
        return True

    # --------------------------------------------------------
    # Vanish
    # --------------------------------------------------------

    elif key_code in (ord("v"), ord("V")):
        effect_controller.trigger_vanish()

    # --------------------------------------------------------
    # Appear
    # --------------------------------------------------------

    elif key_code in (ord("a"), ord("A")):
        effect_controller.trigger_appear()

    # --------------------------------------------------------
    # Reset
    # --------------------------------------------------------

    elif key_code in (ord("r"), ord("R")):

        effect_controller.reset()

        if particle_system is not None:
            particle_system.clear()

        if crow_effect is not None:
            crow_effect.clear()

        if gesture_trigger is not None:
            gesture_trigger.reset()

    # --------------------------------------------------------
    # Select custom background
    # --------------------------------------------------------

    elif key_code in (ord("b"), ord("B")):

        if background_manager is not None:

            new_background = select_background()

            if new_background is not None:

                background_manager.cancel()

                background_manager.background = new_background

                print("[Background] Custom background applied.")

    # --------------------------------------------------------
    # Start environment capture
    # --------------------------------------------------------

    elif key_code in (ord("c"), ord("C")):

        if background_manager is not None:

            background_manager.start()

    # --------------------------------------------------------
    # Finish environment capture
    # --------------------------------------------------------

    elif key_code in (ord("f"), ord("F")):

        if background_manager is not None:

            background_manager.finish()

    # --------------------------------------------------------
    # Cancel environment capture
    # --------------------------------------------------------

    elif key_code in (ord("x"), ord("X")):

        if background_manager is not None:

            background_manager.cancel()

    return False


# ============================================================
# Main application
# ============================================================

def main():

    # --------------------------------------------------------
    # Camera and workers
    # --------------------------------------------------------

    camera = CameraWorker(buffer_size=30)

    hand_worker = HandTrackingWorker()
    rvm_worker = RVMWorker()

    # --------------------------------------------------------
    # Rendering
    # --------------------------------------------------------

    renderer = ForegroundRenderer()

    effect_controller = EffectController(
        vanish_duration=2.6,
        appear_duration=2.6,
        easing=smoothstep,
    )

    crow_effect = CrowEffect()

    sharingan_eyes = SharinganEyeOverlay(
        model_path="models/face_landmarker.task"
    )

    gesture_trigger = GestureTrigger(
        window_size=8,
        threshold=6,
        cooldown_seconds=1.5,
    )

    mask_processor = MaskProcessor(
        smoothing=0.65
    )

    # --------------------------------------------------------
    # Background initialization
    # --------------------------------------------------------

    background = cv2.imread("assets/background.jpg")

    if background is None:
        raise FileNotFoundError(
            "Could not load assets/background.jpg"
        )

    background = cv2.resize(
        background,
        (1280, 720),
        interpolation=cv2.INTER_LINEAR
    )

    background_manager = BackgroundCapture(background)

    # --------------------------------------------------------
    # Tracking variables
    # --------------------------------------------------------

    last_rendered_rvm_id = -1
    last_hand_id = -1

    latest_hand = None

    prev_effect_state = effect_controller.state

    alpha_display = None

    # --------------------------------------------------------
    # Performance variables
    # --------------------------------------------------------

    fps_timer = time.perf_counter()
    last_frame_time = fps_timer

    fps_counter = 0

    mask_ms_acc = 0.0
    comp_ms_acc = 0.0
    disp_ms_acc = 0.0

    # ========================================================
    # Start application
    # ========================================================

    try:

        # ----------------------------------------------------
        # Register workers
        # ----------------------------------------------------

        camera.register_listener(hand_worker.submit_frame)
        camera.register_listener(rvm_worker.submit_frame)

        hand_worker.start()
        rvm_worker.start()
        camera.start()

        print("\nApplication started.")

        print("\nGestures:")
        print("[FIST] Vanish")
        print("[OPEN_PALM] Appear")

        print("\nKeyboard controls:")
        print("[V] Vanish")
        print("[A] Appear")
        print("[R] Reset")
        print("[B] Select custom background")
        print("[C] Start environment capture")
        print("[F] Finish environment capture")
        print("[X] Cancel environment capture")
        print("[Q] Exit\n")

        # ====================================================
        # Main loop
        # ====================================================

        while True:

            # ------------------------------------------------
            # Retrieve latest segmentation result
            # ------------------------------------------------

            rvm_packet = rvm_worker.read_latest()

            if (
                rvm_packet is None
                or rvm_packet["frame_id"] == last_rendered_rvm_id
            ):

                rvm_worker.wait_for_result(timeout=0.03)

                if _handle_key(
                    _poll_key(),
                    effect_controller,
                    None,
                    gesture_trigger,
                    crow_effect,
                    background_manager,
                ):
                    break

                continue

            last_rendered_rvm_id = rvm_packet["frame_id"]

            # ------------------------------------------------
            # Retrieve hand tracking result
            # ------------------------------------------------

            hand_packet = hand_worker.read_latest()

            if hand_packet is not None:

                latest_hand = hand_packet

                if hand_packet["frame_id"] != last_hand_id:

                    last_hand_id = hand_packet["frame_id"]

                    gesture_trigger.update(
                        hand_packet["gestures"],
                        effect_controller,
                    )

            # ------------------------------------------------
            # Retrieve synchronized camera frame
            # ------------------------------------------------

            synchronized_frame = camera.read_frame(
                rvm_packet["frame_id"]
            )

            if synchronized_frame is None:

                synchronized_frame, _ = camera.read_latest()

                if synchronized_frame is None:

                    if _handle_key(
                        _poll_key(),
                        effect_controller,
                        None,
                        gesture_trigger,
                        crow_effect,
                        background_manager,
                    ):
                        break

                    continue

            # ------------------------------------------------
            # Update effect controller
            # ------------------------------------------------

            now_frame = time.perf_counter()

            dt = min(
                0.1,
                max(0.0, now_frame - last_frame_time)
            )

            last_frame_time = now_frame

            effect_snapshot = effect_controller.update(now_frame)

            # ------------------------------------------------
            # Temporal mask stabilization
            # ------------------------------------------------

            t_mask_start = time.perf_counter()

            alpha = mask_processor.process(
                rvm_packet["alpha"]
            )

            mask_ms_acc += (
                time.perf_counter() - t_mask_start
            ) * 1000.0

            # ------------------------------------------------
            # Dynamic background capture
            # ------------------------------------------------

            if background_manager.capturing:

                background_manager.add_frame(
                    synchronized_frame,
                    alpha
                )

            # ------------------------------------------------
            # Crow effect initialization
            # ------------------------------------------------

            if effect_snapshot.state == EffectState.VANISHING:

                if prev_effect_state != EffectState.VANISHING:

                    crow_effect.start(
                        total_duration=effect_controller.vanish_duration,
                        reverse=False,
                    )

            elif effect_snapshot.state == EffectState.APPEARING:

                if prev_effect_state != EffectState.APPEARING:

                    crow_effect.start(
                        total_duration=effect_controller.appear_duration,
                        reverse=True,
                    )

            prev_effect_state = effect_snapshot.state

            # ------------------------------------------------
            # Update crow effect
            # ------------------------------------------------

            if crow_effect.is_active:

                crow_effect.update(
                    dt,
                    alpha=alpha,
                    progress=(
                        effect_snapshot.progress
                        if effect_snapshot.is_animating
                        else None
                    ),
                )

            # =================================================
            # Rendering
            # =================================================

            t_comp_start = time.perf_counter()

            if crow_effect.is_active or effect_snapshot.is_animating:

                p = effect_snapshot.progress

                if effect_snapshot.state == EffectState.VANISHING:

                    eye_intensity = (
                        min(1.0, p / 0.15)
                        *
                        (
                            1.0
                            -
                            max(
                                0.0,
                                min(1.0, (p - 0.55) / 0.30)
                            )
                        )
                    )

                elif effect_snapshot.state == EffectState.APPEARING:

                    eye_intensity = (
                        max(
                            0.0,
                            min(1.0, (p - 0.30) / 0.25)
                        )
                        *
                        (
                            1.0
                            -
                            max(
                                0.0,
                                min(1.0, (p - 0.80) / 0.20)
                            )
                        )
                    )

                else:

                    eye_intensity = 0.0

                # --------------------------------------------
                # Sharingan overlay
                # --------------------------------------------

                fx_frame = sharingan_eyes.apply(
                    synchronized_frame,
                    intensity=eye_intensity,
                    rotation_deg=crow_effect.elapsed * 90.0,
                )

                # --------------------------------------------
                # Render crow effect
                # --------------------------------------------

                render_result = renderer.render(
                    fx_frame,
                    alpha,
                    background_manager.get_background(),
                    opacity=1.0,
                    transform=crow_effect.transform,
                    overlay=crow_effect.overlay,
                )

            else:

                # --------------------------------------------
                # Normal rendering
                # --------------------------------------------

                render_result = renderer.render(
                    synchronized_frame,
                    alpha,
                    background_manager.get_background(),
                    opacity=effect_snapshot.opacity,
                )

            person = render_result.foreground
            composite = render_result.composite
            effective_alpha = render_result.effective_alpha

            comp_ms_acc += (
                time.perf_counter() - t_comp_start
            ) * 1000.0

            # =================================================
            # Display processing
            # =================================================

            t_disp_start = time.perf_counter()

            original_display = synchronized_frame.copy()

            # ------------------------------------------------
            # Hand landmarks
            # ------------------------------------------------

            if latest_hand is not None:

                original_display = hand_worker.tracker.draw(
                    original_display,
                    latest_hand["results"]
                )

                for i, gesture in enumerate(
                    latest_hand["gestures"]
                ):

                    cv2.putText(
                        original_display,
                        gesture,
                        (30, 50 + i * 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

            # ------------------------------------------------
            # Background capture progress
            # ------------------------------------------------

            if background_manager.capturing:

                progress = background_manager.coverage * 100

                cv2.putText(
                    composite,
                    f"CAPTURING BACKGROUND: {progress:.1f}%",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

            # ------------------------------------------------
            # Alpha visualization
            # ------------------------------------------------

            if (
                alpha_display is None
                or alpha_display.shape != effective_alpha.shape
            ):

                alpha_display = np.empty(
                    effective_alpha.shape,
                    dtype=np.uint8
                )

            cv2.convertScaleAbs(
                effective_alpha,
                dst=alpha_display,
                alpha=255.0
            )

            # ------------------------------------------------
            # Frame information
            # ------------------------------------------------

            cv2.putText(
                original_display,
                (
                    f"Frame ID: {rvm_packet['frame_id']} | "
                    f"Effect: {effect_snapshot.state.name} "
                    f"({effect_snapshot.opacity:.2f})"
                ),
                (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            # =================================================
            # Display outputs
            # =================================================

            cv2.imshow(
                "Background Replacement",
                composite
            )

            # Optional debugging windows:
            # cv2.imshow("Original Camera", original_display)
            # cv2.imshow("Extracted Person", person)
            # cv2.imshow("Alpha Matte", alpha_display)

            # ------------------------------------------------
            # Keyboard handling
            # ------------------------------------------------

            should_exit = _handle_key(
                _poll_key(),
                effect_controller,
                None,
                gesture_trigger,
                crow_effect,
                background_manager,
            )

            disp_ms_acc += (
                time.perf_counter() - t_disp_start
            ) * 1000.0

            # =================================================
            # Performance instrumentation
            # =================================================

            fps_counter += 1

            now = time.perf_counter()

            elapsed = now - fps_timer

            if elapsed >= 1.0:

                hands_ms = (
                    latest_hand["processing_ms"]
                    if latest_hand
                    else 0.0
                )

                print(
                    f"Out: {fps_counter / elapsed:4.1f} FPS | "
                    f"Cam: {camera.fps:4.1f} FPS | "
                    f"Hand: {hand_worker.fps:4.1f} FPS "
                    f"({hands_ms:4.1f} ms) | "
                    f"RVM: {rvm_worker.fps:4.1f} FPS "
                    f"({rvm_packet['processing_ms']:4.1f} ms) | "
                    f"Mask: {mask_ms_acc / fps_counter:4.2f} ms | "
                    f"Comp: {comp_ms_acc / fps_counter:4.2f} ms | "
                    f"Disp: {disp_ms_acc / fps_counter:4.2f} ms"
                )

                fps_counter = 0

                mask_ms_acc = 0.0
                comp_ms_acc = 0.0
                disp_ms_acc = 0.0

                fps_timer = now

            if should_exit:
                break

    # ========================================================
    # Cleanup
    # ========================================================

    finally:

        print("\nStopping application...")

        try:

            hand_worker.stop()

        finally:

            try:

                rvm_worker.stop()

            finally:

                sharingan_eyes.close()

                camera.stop()

                cv2.destroyAllWindows()

        print("Application stopped.")


if __name__ == "__main__":
    main()