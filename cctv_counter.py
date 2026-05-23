from ultralytics import YOLO
import math
import cv2
import numpy as np
from supervision.utils.video import VideoInfo, VideoSink
from supervision.detection.core import Detections
from supervision.tracker.byte_tracker.core import ByteTrack
from supervision.annotators.core import BoundingBoxAnnotator, LabelAnnotator
from supervision.detection.tools.polygon_zone import PolygonZone, PolygonZoneAnnotator
from supervision.draw.color import Color
from typing import Optional, Callable


class CCTVCounter:

    @staticmethod
    def _get_video_info(source: str) -> VideoInfo:
        """
        Get VideoInfo from any source (file path or RTSP URL).
        For live streams, total_frames will be 0.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        fps          = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 0 for live streams
        cap.release()
        return VideoInfo(width=width, height=height, fps=fps, total_frames=total_frames)

    @staticmethod
    def get_first_frame(source: str) -> Optional[np.ndarray]:
        """
        Read and return the first frame (RGB) from any source.
        Works with file paths and RTSP URLs.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return None
        ret, frame = cap.read()
        cap.release()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    @staticmethod
    def process_video(
        input_source: str,
        output_video_path: str,
        yolo_model_path: str,
        confidence_threshold: float = 0.5,
        polygon_points: Optional[np.ndarray] = None,
        max_frames: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> dict:
        """
        Count people in a video file OR a live RTSP stream using YOLOv8 + ByteTrack.

        Args:
            input_source         : File path OR RTSP URL (e.g. 'rtsp://user:pass@ip/stream').
            output_video_path    : Where to save the annotated output video.
            yolo_model_path      : YOLO model path/name (e.g. 'yolov8m.pt').
            confidence_threshold : Minimum detection confidence (0.0 – 1.0).
            polygon_points       : Optional polygon zone as np.array [[x,y], ...].
                                   If None, the full frame is used.
            max_frames           : Maximum frames to process. Required for live streams
                                   (set to fps × duration_seconds). For files, defaults
                                   to total_frames when None.
            progress_callback    : Optional callable(current_frame, total_frames).
                                   total_frames equals max_frames for streams.

        Returns:
            dict:
                average_count – average people per frame (int, ceil-rounded)
                unique_count  – total unique individuals tracked
                frame_data    – list of {frame: int, count: int}
        """

        # ── Load model ──────────────────────────────────────────────────────
        yolo_model = YOLO(yolo_model_path)
        yolo_model.fuse()

        # ── Video metadata ───────────────────────────────────────────────────
        video_info   = CCTVCounter._get_video_info(input_source)
        is_stream    = video_info.total_frames == 0  # live stream has no known length

        # Determine effective frame limit
        if max_frames is not None:
            effective_total = max_frames
        elif not is_stream and video_info.total_frames > 0:
            effective_total = video_info.total_frames
        else:
            raise ValueError(
                "max_frames must be provided for live streams "
                "(set to fps × duration_seconds)."
            )

        # ── Polygon zone ─────────────────────────────────────────────────────
        if polygon_points is None:
            polygon_points = np.array([
                [0, video_info.height],
                [video_info.width, video_info.height],
                [video_info.width, 0],
                [0, 0],
            ])

        zone = PolygonZone(
            polygon=polygon_points,
            frame_resolution_wh=video_info.resolution_wh,
        )

        # ── Tracker & annotators ─────────────────────────────────────────────
        tracker        = ByteTrack()
        box_annotator  = BoundingBoxAnnotator(thickness=4)
        zone_annotator = PolygonZoneAnnotator(
            zone=zone, color=Color.white(), thickness=4, text_scale=4, text_thickness=4
        )
        label_annotator = LabelAnnotator()

        # ── Counters ─────────────────────────────────────────────────────────
        total_count = 0
        unique_ids: set = set()
        frame_data: list = []

        # ── Open capture (supports both file and RTSP) ───────────────────────
        cap = cv2.VideoCapture(input_source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {input_source}")

        # ── Main processing loop ─────────────────────────────────────────────
        with VideoSink(output_video_path, video_info) as sink:
            frame_idx = 0
            while frame_idx < effective_total:
                ret, frame = cap.read()
                if not ret:
                    break  # end of file or stream dropped

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results   = yolo_model(frame_rgb)[0]

                detections = Detections.from_ultralytics(results)
                detections = detections[
                    (detections.class_id == 0)
                    & (detections.confidence > confidence_threshold)
                ]

                zone.trigger(detections=detections)
                detections = tracker.update_with_detections(detections)

                if detections.tracker_id is not None:
                    unique_ids.update(detections.tracker_id.tolist())

                labels = [
                    f"#{tracker_id} {results.names[class_id]}"
                    for class_id, tracker_id in zip(
                        detections.class_id, detections.tracker_id
                    )
                ]

                annotated = box_annotator.annotate(scene=frame_rgb.copy(), detections=detections)
                annotated = zone_annotator.annotate(scene=annotated)
                label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

                count_this_frame = len(detections)
                total_count     += count_this_frame
                frame_data.append({"frame": frame_idx + 1, "count": count_this_frame})

                # Convert back to BGR for VideoSink (OpenCV convention)
                sink.write_frame(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

                frame_idx += 1

                if progress_callback is not None:
                    progress_callback(frame_idx, effective_total)

        cap.release()

        frames_processed = len(frame_data)
        average_count = math.ceil(total_count / frames_processed) if frames_processed > 0 else 0

        return {
            "average_count": average_count,
            "unique_count" : len(unique_ids),
            "frame_data"   : frame_data,
        }


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    # File mode
    result = CCTVCounter.process_video(
        input_source      = "people-walking.mp4",
        output_video_path = "people-walking-result.mp4",
        yolo_model_path   = "yolov8m.pt",
    )
    print(f"Average count : {result['average_count']}")
    print(f"Unique count  : {result['unique_count']}")
