import sys
import argparse
from argparse import Namespace
from ultralytics import YOLO
# import coremltools as ct

DEFAULT_ARGS = Namespace(
    ckpt="last.pt",
    imgsz=1280
)


def parse_args():
    """Create and return the argument parser."""
    parser = argparse.ArgumentParser(description="YOLO CoreML Export Script")
    parser.add_argument("--ckpt", type=str, default="last.pt", help="Path to the YOLO model checkpoint (.pt file)")
    parser.add_argument("--imgsz", type=int, default=1280, help="Image size used during CoreML export")
    args = parser.parse_args()
    return args


def main():
    if len(sys.argv) > 1:
        args = parse_args()
    else:
        args = DEFAULT_ARGS
    # yolo_model = YOLO('../../models/demo_models/SemmelDemo04.pt')  # load yolo_model
    # yolo_model.export(format="coreml", imgsz=1280, nms=True)  # export yolo_model
    # coreml_model = ct.models.MLModel('resources/Semmel51.mlpackage')  # load coreml_model
    yolo_model = YOLO(args.ckpt)
    yolo_model.export(format="coreml", imgsz=args.imgsz, nms=True)  # export yolo_model


if __name__ == "__main__":
    main()
