"""Site settings and command-line arguments shared by the segmentation scripts.

Each site's model is a YOLOv8n-seg instance-segmentation model trained on its own annotated dataset
(YOLOv8 export from Roboflow; not included). Pass the export folder with --data (it contains data.yaml and
train/ valid/ test/ with images/ and labels/)."""
import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SITES = {
    "eyelid":     dict(class_name="Conjuctiva", run="conjunctiva_yolov8n"),   # class name as annotated
    "fingertips": dict(class_name="FingerTips", run="fingertips_yolov8n"),
    "palm":       dict(class_name="PalmDetection", run="palm_yolov8n"),
}


def parse(description, need_weights=False):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=list(SITES), required=True)
    ap.add_argument("--data", required=True, help="YOLOv8 dataset export folder (contains data.yaml)")
    ap.add_argument("--out", default=None, help="default: outputs/segmentation/<site>")
    if need_weights:
        ap.add_argument("--weights", default=None, help="default: <out>/runs/<run>/weights/best.pt")
    a = ap.parse_args()
    a.data = Path(a.data)
    a.out = Path(a.out) if a.out else REPO / "outputs" / "segmentation" / a.site
    a.class_name, a.run = SITES[a.site]["class_name"], SITES[a.site]["run"]
    if need_weights and a.weights is None:
        a.weights = a.out / "runs" / a.run / "weights" / "best.pt"
    return a
