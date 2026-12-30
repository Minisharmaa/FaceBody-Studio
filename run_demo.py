"""Start the face_pose demo:  python run_demo.py  [optional: path to a video]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from facepose.gui import main  # noqa: E402

if __name__ == "__main__":
    main()
