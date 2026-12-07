import json
from pathlib import Path
from video_info import get_video_info
from ingestion.frame_extractor import extract_frames
from ingestion.audio_extractor import extract_audio

def run_ingestion(video_path):
    video_path=Path(video_path)
    video_id=video_path.stem
    
    processed_dir=Path("data/processes")/video_id
    frames_dir=Path("data/frames")/video_id
    audio_path=Path("data/audio")/f"{video_id}.wav"
    
    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    
    print("\n[1/4] Reading video information...")
    info=get_video_info(video_path)
    info["video_id"]=video_id
    info["status"]="processing"
    
    print("\n[2/4] Extracting frames...")
    frames=extract_frames(
        video_path=video_path,
        output_dir=frames_dir,
        sample_interval=1.0
    )
    
    print("\n[3/4] Extracting audio...")
    audio_status="not_avaliable"
    
    try:
        extract_audio(video_path,audio_path)
        audio_status="extracted"
    except Exception as error:
        print("Audio extraction skipped:", error)

    print("\n[4/4] Saving metadata...")
    info["frame_count"]=len(frames)
    info["frames_metadata"]=str(
        frames_dir/"frames.json"
    )
    info["audio_path"]=(
        str(audio_path)
        if audio_status=="extracted"
        else None
    )
    
    info["audio_status"]=audio_status
    info["status"]="indexed"
    
    metadata_path=processed_dir/"video.json"
    
    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file :
        json.dump(
            info,
            file,
            ensure_ascii=False,
            indent=4
        )
    print("\nIngestion completed!")
    print("Metadata:", metadata_path)


if __name__ == "__main__":

    run_ingestion("data/videos/sample.mp4")
    