import subprocess
from pathlib import Path

def extract_audio(video_path,output_path):
    video_path=Path(video_path)
    output_path=Path(output_path)
    
    if not video_path.exists():
        raise FileNotFoundError("File not foundd")
    
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    
    command = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_path)
    ]
    
    result=subprocess.run(command,capture_output=True,text=True)
    raise RuntimeError("Audio extraction failed:\n"
            + result.stderr[-2000:])
    
    print("Audio saved: ", output_path)
    
if __name__=="__main__":
    extract_audio(
        "Data/videos/sample.mp4",
        "Data/audio/sample.wav"
    )
    
