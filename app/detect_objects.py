import json
from pathlib import Path

import torch
import cv2
from ultralytics import YOLO


def detect_objects():
    frames_dir = Path("data/frames/sample")
    metadata_file = frames_dir / "frames.json"

    output_dir = Path("data/processed/sample/detections")
    annotated_dir = output_dir / "annotated"

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    with open(metadata_file, "r", encoding="utf-8") as f:
        frames_metadata = json.load(f)

    timestamp_map = {
        Path(item["frame_path"]).name: item["timestamp_seconds"]
        for item in frames_metadata
    }

    device = 0 if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = YOLO("yolo11n.pt")

    image_paths = sorted(frames_dir.glob("*.jpg"))

    all_detections = []
    for image_path in image_paths:
        print("Processing:", image_path.name)
        results = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            device=device,
            verbose=False
        )

        result = results[0]
        timestamp = timestamp_map.get(image_path.name)

        frame_detections = []
        if result.boxes is not None:
            for box in result.boxes:
                coordinates = box.xyxy[0].cpu().tolist()
                confidence = float(box.conf[0].item())  
                class_id = int(box.cls[0].item())

                class_name = result.names[class_id]
                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bbox_xyxy": [
                        round(value, 2) for value in coordinates
                    ]
                }
                frame_detections.append(detection)

       
        annotated_image = result.plot()
        annotated_path = annotated_dir / image_path.name

        cv2.imwrite(
            str(annotated_path),
            annotated_image
        )

        all_detections.append({
            "frame_name": image_path.name,
            "timestamp_seconds": timestamp,
            "detections_count": len(frame_detections),
            "detections": frame_detections,
            "annotated_path": str(annotated_path)
        })

    all_confidences = [
    detection["confidence"]
    for frame in all_detections
    for detection in frame["detections"]
]

    
    output_file = output_dir / "detections.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            all_detections,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\nDetection completed!")
    print("Frames processed:", len(image_paths))
    print("Results saved to:", output_file)


if __name__ == "__main__":
    detect_objects()