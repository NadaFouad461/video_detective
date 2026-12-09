import json
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker


def track_objects():
    detections_file = Path("data/processed/sample/detections/detections.json")
    frames_dir = Path("data/frames/sample")

    output_dir = Path("data/processed/sample/tracking")
    annotated_dir = output_dir / "annotated"

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    if not detections_file.exists():
        raise FileNotFoundError(f"Detection file not found: {detections_file}")

    with open(detections_file, "r", encoding="utf-8") as f:
        frames_data = json.load(f)

    tracker = ByteTrackTracker(
    track_activation_threshold=0.25,
    lost_track_buffer=90,
    minimum_iou_threshold=0.2,
    frame_rate=1,
    minimum_consecutive_frames=1
    )

    tracked_frames = []
    unique_track_ids = set()

    for frame_data in frames_data:
        frame_name = frame_data["frame_name"]
        timestamp = frame_data.get("timestamp_seconds")

        print("Tracking:", frame_name)

        original_detections = frame_data.get("detections", [])
        xyxy = np.array(
            [d["bbox_xyxy"] for d in original_detections],
            dtype=np.float32
        ).reshape(-1, 4)

        confidence = np.array(
            [d["confidence"] for d in original_detections],
            dtype=np.float32
        )
        class_ids = np.array(
            [d["class_id"] for d in original_detections],
            dtype=int
        )

        detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_ids
        )

        tracked = tracker.update(detections)
        frame_tracks = []

        image_path = frames_dir / frame_name
        image = cv2.imread(str(image_path))

        if tracked.tracker_id is not None:
            for i in range(len(tracked)):
                track_id = int(tracked.tracker_id[i])
                if track_id == -1: 
                    continue

                class_id = int(tracked.class_id[i])
                score = float(tracked.confidence[i])
                x1, y1, x2, y2 = tracked.xyxy[i].tolist()

                class_name = next(
                    (
                        d["class_name"]
                        for d in original_detections
                        if d["class_id"] == class_id
                    ),
                    str(class_id)
                )
                track = {
                    "track_id": track_id,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(score, 4),
                    "bbox_xyxy": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2)
                    ]
                }
                frame_tracks.append(track)
                unique_track_ids.add(track_id)

                if image is not None:
                    color = (
                        (track_id * 37) % 255,
                        (track_id * 67) % 255,
                        (track_id * 97) % 255
                    )
                    cv2.rectangle(
                        image,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        color,
                        2
                    )
                    label = f"{class_name} ID: {track_id}"

                    cv2.putText(
                        image,
                        label,
                        (int(x1), max(20, int(y1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

        if image is not None:
            annotated_path = annotated_dir / frame_name
            cv2.imwrite(str(annotated_path), image)
        else:
            print("Warning: Could not read frame:", image_path)

        tracked_frames.append({
            "frame_name": frame_name,
            "timestamp_seconds": timestamp,
            "tracks_count": len(frame_tracks),
            "tracks": frame_tracks
        })

    output_file = output_dir / "tracks.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            tracked_frames,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\nTracking completed!")
    print("Frames processed:", len(tracked_frames))
    print("Unique track IDs:", len(unique_track_ids))
    print("Results saved to:", output_file)
    print("Annotated frames saved to:", annotated_dir)


if __name__ == "__main__":
    track_objects()