from copy import copy
from ultralytics.engine.trainer import BaseTrainer as _BaseTrainer
from ultralytics.models.yolo.detect import DetectionTrainer as _DetectionTrainer
from ultralytics.utils import RANK, LOGGER
from ultralytics.utils.torch_utils import unwrap_model
from .coco_dataset import build_coco_dataset

from .detection_model import DetectionModel
from .detection_validator import DetectionValidator
from .cls_feat_proj_head import ClsFeatProjHead
from .cls_feat_scheduler import ClsFeatScheduler


class BaseTrainer(_BaseTrainer):
    def __init__(self, *args, **kwargs) -> None:
        LOGGER.warning("[Modded] BaseTrainer")
        super().__init__(*args, **kwargs)

    def get_dataset(self):
        if not isinstance(self.args.data, dict):
            return super().get_dataset()
        data = self.args.data.copy()
        if self.args.single_cls:
            data.update(names={0: "item"}, nc=1)
        return data

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay,
                                            iterations=iterations)
        cls_feat_proj_head_params = [
            v for k, v in unwrap_model(model).named_parameters()
            if v.requires_grad and k.startswith("cls_feat_proj_head")
        ]

        if cls_feat_proj_head_params:
            projection_group = min(optimizer.param_groups, key=lambda group: group["lr"]).copy()
            lr = getattr(self.args, "cls_feat_proj_head_lr", None) or projection_group["lr"]
            if "use_muon" in projection_group:
                projection_group["use_muon"] = False  # This group also contains one-dimensional biases.

            cls_feat_proj_head_ids = {id(p) for p in cls_feat_proj_head_params}
            for group in optimizer.param_groups:
                group['params'] = [p for p in group['params'] if id(p) not in cls_feat_proj_head_ids]
            optimizer.add_param_group({
                **projection_group,
                "params": cls_feat_proj_head_params,
                "lr": lr,
                "initial_lr": lr,
                "weight_decay": 0.0,
                "param_group": "cls_feat_proj_head",
            })
            LOGGER.warning(f"[Modded] Moved cls_feat_proj_head to new group lr={lr}")

        return optimizer


_DetectionTrainer.__bases__ = (BaseTrainer,)


class DetectionTrainer(_DetectionTrainer):
    def __init__(self, *args, **kwargs) -> None:
        LOGGER.warning("[Modded] DetectionTrainer")
        super().__init__(*args, **kwargs)

    def build_dataset(self, img_path, mode="train", batch=None):
        if "train_ann" in self.data:
            return build_coco_dataset(self, img_path, mode, batch)
        return super().build_dataset(img_path, mode, batch)

    def _setup_train(self):
        super()._setup_train()
        model = unwrap_model(self.model)
        if getattr(model, "criterion", None) is None:  # Default done in BaseModel forward
            model.criterion = model.init_criterion()
        if getattr(self.args, "cls_feat_scheduler", None) is not None:
            self.add_callback("on_train_epoch_start", ClsFeatScheduler(self).on_train_epoch_start)
            self.add_callback("on_train_epoch_end", ClsFeatScheduler(self).on_train_epoch_end)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if hasattr(self.args, "cls_feat_proj_head"):
            LOGGER.warning("[Modded] adding cls_feat_proj_head")
            kwargs = {
                k.removeprefix("cls_feat_"): v
                for k, v in vars(self.args).items()
                if k.startswith("cls_feat_")
            }
            # kwargs['dim'] = model.model[-1].cv3[0][-2][-1].conv.out_channels
            kwargs['dim'] = model.model[-1].cv3[0][-1].in_channels
            model.cls_feat_proj_head = ClsFeatProjHead(**kwargs) if kwargs["proj_head"] is not None else None
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """Return a DetectionValidator for YOLO model validation."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "cls_feat_loss"
        return DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )
