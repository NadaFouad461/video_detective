import cv2
import json
from pathlib import Path

def get_video_info(video_path):
    video_path=Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"File not found at {video_path}")

    cap=cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("cannot oopen video file")
    
    fps=cap.get(cv2.CAP_PROP_FPS)
    total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration=total_frames/fps if fps>0 else 0
    
    info={
        "fileName":video_path.name,
        "fps":fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_seconds":round(duration,2)
    }
    
    cap.release()
    return info

if  __name__ =="__main__":
    video_path="Data/videos/sample.mp4"
    info=get_video_info(video_path)
    print(json.dumps(info,indent=4))
    
    
