import cv2
import json
from pathlib import Path
from tqdm import tqdm


def extract_frames(video_path, output_dir, sample_interval=1.0):
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"File not found in {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video fps")

    saved_frames = []
    frame_index = 0
    next_sample_time = 0.0
    saved_count = 0

    progress = tqdm(total=total_frames, desc="Extracting frames")

    while True:
        success, frame = cap.read()
        if not success:
            break

        timestamp = frame_index / fps
        if timestamp >= next_sample_time:
            filename = f"frame_{saved_count:06d}.jpg"
            frame_path = output_dir / filename

            cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 90]
            )

            saved_frames.append({
                "frame_id": saved_count,
                "source_frame_index": frame_index,
                "timestamp_seconds": round(timestamp, 3),
                "frame_path": str(frame_path)
            })

            saved_count += 1
            next_sample_time += sample_interval

        frame_index += 1
        progress.update(1)

    
    progress.close()
    cap.release()

    metadata_path = output_dir / "frames.json"
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(saved_frames, file, ensure_ascii=False, indent=4)

    print(f"\nSaved {saved_count} frames")
    print(f"Metadata: {metadata_path}")
    return saved_frames



if __name__ == "__main__":
    extract_frames(
        video_path="data/videos/sample.mp4",
        output_dir="data/frames/sample",
        sample_interval=1.0
    )