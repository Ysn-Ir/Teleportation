class ResultSynchronizer:

    def __init__(self):
        self.last_frame_id = -1

    def synchronize(self, camera, hand_worker, rvm_worker):

        hand_history = hand_worker.read_history()
        rvm_history = rvm_worker.read_history()

        if not hand_history or not rvm_history:
            return None

        hand_by_id = {
            packet["frame_id"]: packet
            for packet in hand_history
        }

        rvm_by_id = {
            packet["frame_id"]: packet
            for packet in rvm_history
        }

        common_ids = (
            hand_by_id.keys() & rvm_by_id.keys()
        )

        available_ids = [
            frame_id
            for frame_id in common_ids
            if frame_id > self.last_frame_id
        ]

        if not available_ids:
            return None

        frame_id = max(available_ids)

        frame = camera.read_frame(frame_id)

        if frame is None:
            return None

        self.last_frame_id = frame_id

        return {
            "frame_id": frame_id,
            "frame": frame,
            "hands": hand_by_id[frame_id],
            "rvm": rvm_by_id[frame_id]
        }