import argparse
import os
import site
import sys
from argparse import Namespace
from pathlib import Path
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # index 1 — local imports
sys.path.insert(0, site.getsitepackages()[0])  # index 0 — conda site-packages (priority)

from ultralytics import YOLO
from ultralytics.nn.modules.transformer import AIFI, MSDeformAttn

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parents[0] / "src"))

from src.coreml.coreml_position_embedding import coreml_position_embedding
from src.coreml.coreml_deformable_attention import coreml_deformable_attention


DEFAULT_ARGS = Namespace(
    # exp_dir="../results/yolo11/07Demo",
    exp_dir="../results/rtdetr/07Demo_rtdetr",
)


def parse_args() -> Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description="Ultralytics Core ML Deployment")
    parser.add_argument("--exp_dir", type=str, default=None, help="Experiment directory")
    parser.add_argument("--args_file", type=str, default=None, help="Experiment description file")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path")

    args = parser.parse_args()
    if args.exp_dir is not None:
        assert args.ckpt is None and args.args_file is None, "--exp_dir cannot be combined with --ckpt or --args_file"
    return args


def resolve_exp(args: Namespace) -> None:
    if args.exp_dir is not None:
        args.args_file = os.path.join(args.exp_dir, "args.yaml")
        with os.scandir(args.exp_dir) as files:
            checkpoints = sorted([file.path for file in files if file.is_file() and file.name.endswith(".pt")])
        args.ckpt = checkpoints[0]


def main():
    if len(sys.argv) > 1:
        args = parse_args()
    else:
        args = DEFAULT_ARGS

    resolve_exp(args)
    print(args.ckpt)

    model = YOLO(args.ckpt)

    model_type = "yolo"  # default
    imgsz = 1280  # default
    if args.args_file is not None and Path(args.args_file).exists():
        with open(args.args_file) as f:
            args = yaml.safe_load(f)
        model.overrides.update(args)
        model_type = "yolo" if "yolo" in args.get("model",  "") else "rtdetr" if "rtdetr" in args.get("model",  "") else None
        imgsz = args.get("imgsz", 1280)  # YAML value if present

    if model_type == "yolo":
        model.export(format="coreml", imgsz=imgsz, nms=True)

    if model_type == "rtdetr":
        original_embedding = AIFI.build_2d_sincos_position_embedding
        original_attention = MSDeformAttn.forward
        AIFI.build_2d_sincos_position_embedding = staticmethod(coreml_position_embedding)
        MSDeformAttn.forward = coreml_deformable_attention
        try:
            model.export(format="coreml", imgsz=imgsz, nms=False)
        finally:
            AIFI.build_2d_sincos_position_embedding = staticmethod(original_embedding)
            MSDeformAttn.forward = original_attention


if __name__ == "__main__":
    main()

    # import coremltools as ct

    # yolo_model = YOLO('../../models/demo_models/SemmelDemo04.pt')  # load yolo_model
    # yolo_model.export(format="coreml", imgsz=1280, nms=True)  # export yolo_model
    # coreml_model = ct.models.MLModel('resources/Semmel51.mlpackage')  # load coreml_model
