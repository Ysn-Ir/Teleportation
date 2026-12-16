import cv2
import torch
import numpy as np
import time


class PersonSegmenter:

    def __init__(
        self,
        model_path="models/rvm_mobilenetv3_fp16.torchscript",
        downsample_ratio=0.25
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = torch.jit.load(
            model_path,
            map_location=self.device
        )

        self.model.eval()

        self.model_dtype = next(self.model.parameters()).dtype

        self.downsample_ratio = downsample_ratio

        # RVM recurrent states
        self.rec = [None] * 4
        self._rgb_buf = None

        self.frame_count = 0

        print(f"RVM running on: {self.device}")
        print(f"Model precision: {self.model_dtype}")

        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA: {torch.version.cuda}")

    @torch.no_grad()
    def segment(self, frame):

        # -------------------------
        # 1. Preprocessing (transfer uint8 -> GPU, normalize on GPU)
        # -------------------------
        t0 = time.perf_counter()

        if self._rgb_buf is None or self._rgb_buf.shape != frame.shape:
            self._rgb_buf = np.empty_like(frame)

        cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
            dst=self._rgb_buf
        )

        tensor = torch.from_numpy(self._rgb_buf).to(
            device=self.device,
            non_blocking=True
        )
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=self.model_dtype).div_(255.0)

        t_prep = time.perf_counter()

        # -------------------------
        # 2. RVM inference
        # -------------------------
        fgr, pha, *self.rec = self.model(
            tensor,
            *self.rec,
            self.downsample_ratio
        )

        t_inf = time.perf_counter()

        # -------------------------
        # 3. Alpha postprocessing (.cpu() synchronizes GPU->CPU)
        # -------------------------
        alpha = pha[0, 0].float().cpu().numpy()

        t_end = time.perf_counter()

        # -------------------------
        # 4. Profiling
        # -------------------------
        self.frame_count += 1

        if self.frame_count % 30 == 0:
            prep_ms = (t_prep - t0) * 1000
            inf_ms = (t_inf - t_prep) * 1000
            post_ms = (t_end - t_inf) * 1000
            total_ms = (t_end - t0) * 1000
            print(
                f"[RVM] "
                f"Preprocess: {prep_ms:6.2f} ms | "
                f"Inference+Sync: {inf_ms + post_ms:6.2f} ms | "
                f"Total: {total_ms:6.2f} ms"
            )

        return alpha

    def reset(self):
        self.rec = [None] * 4

    def close(self):
        self.reset()

        del self.model

        if self.device.type == "cuda":
            torch.cuda.empty_cache()