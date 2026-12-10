import torch
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss as _v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from .class_losses_weighted import ClassLossWeighted
from .class_weights import class_weights
from .cls_feat_loss import ClsFeatLoss


class v8DetectionLoss(_v8DetectionLoss):
    def __init__(self, model, *args, **kwargs) -> None:
        LOGGER.warning("[Modded] v8DetectionLoss")
        super().__init__(model, *args, **kwargs)

        self.bce_loss = ClassLossWeighted(**class_weights[getattr(model.args, "class_weights", None)]).to(self.device)

        self.cls_feat_loss = None
        self.cls_feat_proj_head = None
        if getattr(self.hyp, "cls_feat_loss", None) is not None:
            self.hyp.cls_feat = getattr(self.hyp, "cls_feat", 0)
            kwargs = {
                k.removeprefix("cls_feat_"): v
                for k, v in vars(self.hyp).items()
                if k.startswith("cls_feat_")
            }
            LOGGER.warning(kwargs)
            self.cls_feat_loss = ClsFeatLoss(**kwargs).to(self.device)
            self.cls_feat_proj_head = getattr(model, "cls_feat_proj_head", None)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, any]) -> tuple:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size and return foreground mask and
        target indices.
        """
        # >>> MOD
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, feats
        logging_loss = torch.zeros(4, device=self.device)  # logging_loss = torch.zeros(4, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        cls_feats = [f.flatten(2).permute(0, 2, 1).contiguous() for f in preds["cls_feats"]]
        cls_feats = torch.cat([f for f in cls_feats], dim=1)
        # <<< MOD
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss with optional class weighting
        # >>> MOD
        # bce_loss = self.bce(pred_scores, target_scores.to(dtype))  # (bs, num_anchors, nc)
        # if self.class_weights is not None:
        #     bce_loss *= self.class_weights
        # loss[1] = bce_loss.sum() / target_scores_sum  # BCE
        class_loss = self.bce_loss(pred_scores, target_scores.to(dtype))  # (bs, num_anchors, nc)
        if self.class_weights is not None:
            class_loss *= self.class_weights
        loss[1] = class_loss.sum() / target_scores_sum
        # <<< MOD
        # >>> MOD
        if self.cls_feat_loss is not None:
            cls_feats = cls_feats[fg_mask]
            # Exclude foreground matches whose class target scores are all zero.
            nonzero_iou_mask = target_scores[fg_mask].any(dim=-1)
            if self.cls_feat_proj_head is not None:
                cls_feats = self.cls_feat_proj_head(cls_feats)
            loss[3] = cls_feats.sum() * 0  # Keep the projection head in the graph on empty-GT batches.
            # loss[3] = loss[3] = self.cls_feat_loss(cls_feats=cls_feats, target_scores=target_scores[fg_mask].detach())
            if nonzero_iou_mask.sum():
                loss[3] = self.cls_feat_loss(
                    cls_feats=cls_feats[nonzero_iou_mask],
                    target_scores=target_scores[fg_mask][nonzero_iou_mask].detach(),
                )
            logging_loss[3] = loss[3].clone().detach()
            loss[3] *= self.hyp.cls_feat
        # <<< MOD
        # Bbox loss
        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain
        # >>> MOD
        logging_loss[:3] = loss[:3].clone().detach()
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(("box_loss", "cls_loss", "dfl_loss", "cls_feat_loss"), logging_loss)),
        )  # loss(box, cls, dfl, feat)
        # <<< MOD
