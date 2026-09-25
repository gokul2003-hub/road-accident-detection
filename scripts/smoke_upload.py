import sys
import time
import urllib.request
from pathlib import Path


def build_multipart(field_name: str, file_path: Path, content_type: str = "video/mp4"):
    boundary = f"----boundary{int(time.time() * 1000)}"
    data = file_path.read_bytes()

    parts = []
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        (
            f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode()
    )
    parts.append(data)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    return boundary, body


def main():
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000"
    video_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("uploads/test_video.mp4")
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    boundary, body = build_multipart("video", video_path)

    req = urllib.request.Request(
        f"{base_url}/upload",
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
    )

    opener = urllib.request.build_opener(urllib.request.HTTPRedirectHandler())
    resp = opener.open(req, timeout=60)
    print("status", resp.status)
    print("final_url", resp.geturl())


if __name__ == "__main__":
    main()

