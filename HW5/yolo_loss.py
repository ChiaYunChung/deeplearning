import torch
import torch.nn as nn
import torch.nn.functional as F
import math
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='none'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: predictions after sigmoid, shape [N, *]
        targets: ground truth labels (0 or 1), shape [N, *]
        """
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        probs = torch.sigmoid(inputs)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_loss = alpha_t * (1 - p_t) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
        
class BoxLoss(nn.Module):
    def __init__(self, loss_type='giou'):
        super(BoxLoss, self).__init__()
        self.type = loss_type

    def forward(self, pred_boxes, target_boxes, anchors):
        """
        pred_boxes: [bsz, grid, grid, anchors, 4] (raw predictions)
        target_boxes: [bsz, grid, grid, anchors, 4] (encoded targets)
        anchors: list of (w, h) for the anchors at this scale (normalized 0-1)
        """
        bsz, grid, _, num_anchors, _ = pred_boxes.size()
        device = pred_boxes.device
        dtype = pred_boxes.dtype

        anchors = torch.tensor(anchors, device=device, dtype=dtype).view(1, 1, 1, num_anchors, 2)

        # coordinate offset for each grid cell
        grid_range = torch.arange(grid, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(grid_range, grid_range, indexing='ij')
        grid_x = grid_x.view(1, grid, grid, 1, 1)
        grid_y = grid_y.view(1, grid, grid, 1, 1)

        # 將 grid_x 和 grid_y 合併以便於解碼 [1, grid, grid, 1, 2]
        grid_xy = torch.cat((grid_x, grid_y), dim=-1)
        
        eps = 1e-7 # 避免除以零

        if self.type == 'giou':
            ##################YOUR CODE HERE##########################
            # 1. predicted centre (cell offset) and size
            # 2. target centre still stored as cell offset, convert to same system
            # 3. Convert both to image-normalised coordinates
            # 4. boxes to corner format
            # 5. Intersection box
            # 6. union area
            # 7. smallest enclosing box

            # 1. 解碼預測框 (Decode predicted boxes)
            # (tx, ty) -> sigmoid -> + grid offset -> / grid size
            pred_xy_decoded = (torch.sigmoid(pred_boxes[..., :2]) + grid_xy) / grid
            # 限制 raw w, h 預測值在 [-10, 10] 之間，防止 exp() 爆炸
            pred_boxes_clamped = pred_boxes[..., 2:].clamp(-10, 10)
            # (tw, th) -> exp -> * anchor size
            pred_wh_decoded = torch.exp(pred_boxes_clamped) * anchors
            pred_boxes_decoded = torch.cat((pred_xy_decoded, pred_wh_decoded), dim=-1) # (x_c, y_c, w, h)

            # 2. 解碼目標框 (Decode target boxes)
            target_xy_decoded = (target_boxes[..., :2] + grid_xy) / grid
            target_wh_decoded = torch.exp(target_boxes[..., 2:]) * anchors
            target_boxes_decoded = torch.cat((target_xy_decoded, target_wh_decoded), dim=-1) # (x_c, y_c, w, h)

            # 3. 轉換為 (x1, y1, x2, y2) 格式
            pred_x1y1 = pred_boxes_decoded[..., :2] - pred_boxes_decoded[..., 2:] / 2
            pred_x2y2 = pred_boxes_decoded[..., :2] + pred_boxes_decoded[..., 2:] / 2
            target_x1y1 = target_boxes_decoded[..., :2] - target_boxes_decoded[..., 2:] / 2
            target_x2y2 = target_boxes_decoded[..., :2] + target_boxes_decoded[..., 2:] / 2

            # 4. Intersection box (交集)
            inter_x1y1 = torch.max(pred_x1y1, target_x1y1)
            inter_x2y2 = torch.min(pred_x2y2, target_x2y2)
            inter_wh = (inter_x2y2 - inter_x1y1).clamp(min=0)
            
            # 5. Intersection area
            inter_area = inter_wh[..., 0] * inter_wh[..., 1]

            # 6. Union area (聯集)
            pred_area = (pred_x2y2[..., 0] - pred_x1y1[..., 0]) * (pred_x2y2[..., 1] - pred_x1y1[..., 1])
            target_area = (target_x2y2[..., 0] - target_x1y1[..., 0]) * (target_x2y2[..., 1] - target_x1y1[..., 1])
            union = pred_area + target_area - inter_area + eps

            # IoU
            iou = inter_area / union

            # 7. Smallest enclosing box (最小閉包區域 C)
            c_x1y1 = torch.min(pred_x1y1, target_x1y1)
            c_x2y2 = torch.max(pred_x2y2, target_x2y2)
            c_wh = (c_x2y2 - c_x1y1).clamp(min=0)
            c_area = c_wh[..., 0] * c_wh[..., 1] + eps
            ##########################################################
            giou = iou - (c_area - union) / (c_area + eps)
            giou_loss = 1.0 - giou
            
            return giou_loss.squeeze(-1)
        elif self.type == 'ciou':
            ##################YOUR CODE HERE##########################
            # 1. predicted centre (cell offset) and size
            # 2. target centre still stored as cell offset, convert to same system
            # 3. Convert both to image-normalised coordinates
            # 4. boxes to corner format
            # 5. Intersection box
            # 6. union area
            # 7. smallest enclosing box

            # 1. 解碼預測框 (Decode predicted boxes)
            # (tx, ty) -> sigmoid -> + grid offset -> / grid size
            pred_xy_decoded = (torch.sigmoid(pred_boxes[..., :2]) + grid_xy) / grid
            # 限制 raw w, h 預測值在 [-10, 10] 之間，防止 exp() 爆炸
            pred_boxes_clamped = pred_boxes[..., 2:].clamp(-10, 10)
            # (tw, th) -> exp -> * anchor size
            pred_wh_decoded = torch.exp(pred_boxes_clamped) * anchors
            pred_boxes_decoded = torch.cat((pred_xy_decoded, pred_wh_decoded), dim=-1) # (x_c, y_c, w, h)

            # 2. 解碼目標框 (Decode target boxes)
            target_xy_decoded = (target_boxes[..., :2] + grid_xy) / grid
            target_wh_decoded = torch.exp(target_boxes[..., 2:]) * anchors
            target_boxes_decoded = torch.cat((target_xy_decoded, target_wh_decoded), dim=-1) # (x_c, y_c, w, h)

            # 3. 轉換為 (x1, y1, x2, y2) 格式
            pred_x1y1 = pred_boxes_decoded[..., :2] - pred_boxes_decoded[..., 2:] / 2
            pred_x2y2 = pred_boxes_decoded[..., :2] + pred_boxes_decoded[..., 2:] / 2
            target_x1y1 = target_boxes_decoded[..., :2] - target_boxes_decoded[..., 2:] / 2
            target_x2y2 = target_boxes_decoded[..., :2] + target_boxes_decoded[..., 2:] / 2

            # 4. Intersection box (交集)
            inter_x1y1 = torch.max(pred_x1y1, target_x1y1)
            inter_x2y2 = torch.min(pred_x2y2, target_x2y2)
            inter_wh = (inter_x2y2 - inter_x1y1).clamp(min=0)
            
            # 5. Intersection area
            inter_area = inter_wh[..., 0] * inter_wh[..., 1]

            # 6. Union area (聯集)
            pred_area = (pred_x2y2[..., 0] - pred_x1y1[..., 0]) * (pred_x2y2[..., 1] - pred_x1y1[..., 1])
            target_area = (target_x2y2[..., 0] - target_x1y1[..., 0]) * (target_x2y2[..., 1] - target_x1y1[..., 1])
            union = pred_area + target_area - inter_area + eps

            # IoU
            iou = inter_area / union

            # 7. Smallest enclosing box (CIoU 也需要)
            c_x1y1 = torch.min(pred_x1y1, target_x1y1)
            c_x2y2 = torch.max(pred_x2y2, target_x2y2)
            c_wh = (c_x2y2 - c_x1y1).clamp(min=0)
            
            # --- 8. 計算 CIoU 懲罰項 ---
            
            # 懲罰項 1: 中心點距離 (Distance Penalty)
            # (rho^2) = 預測中心點和目標中心點的「歐氏距離平方」
            center_dist_sq = (
                (pred_boxes_decoded[..., 0] - target_boxes_decoded[..., 0]) ** 2 +
                (pred_boxes_decoded[..., 1] - target_boxes_decoded[..., 1]) ** 2
            )
            
            # (c^2) = 最小閉包框的「對角線距離平方」
            c_diag_sq = c_wh[..., 0] ** 2 + c_wh[..., 1] ** 2 + eps
            
            # 距離懲罰
            dist_penalty = center_dist_sq / c_diag_sq
            
            # 懲罰項 2: 長寬比 (Aspect Ratio Penalty)
            pred_w = pred_wh_decoded[..., 0]
            pred_h = pred_wh_decoded[..., 1]
            target_w = target_wh_decoded[..., 0]
            target_h = target_wh_decoded[..., 1]

            # v = (4/pi^2) * (atan(w_gt/h_gt) - atan(w_pred/h_pred))^2
            v = (4 / (math.pi ** 2)) * torch.pow(
                torch.atan(target_w / (target_h + eps)) - torch.atan(pred_w / (pred_h + eps)),
                2
            )
            
            # alpha (權重)
            # alpha = v / ( (1 - iou) + v )
            # 使用 .detach() 避免 v 對 alpha 產生梯度，alpha 只是個權重
            alpha = v.detach() / (1 - iou.detach() + v.detach() + eps)
            
            # 最終 CIoU Loss
            # Loss = 1 - IoU + Penalty_Distance + Penalty_Aspect_Ratio
            ciou_loss = (1.0 - iou) + dist_penalty + (alpha * v)
            
            return ciou_loss.squeeze(-1)


        elif self.type == 'mse':
            ##################YOUR CODE HERE##########################
            #### MSE box loss ####
            ## hints: decode predicted boxes, compute MSE loss on box coordinates
            ## Don't forget to caculate w, h mse in log space.

            # 對 x, y 使用 BCEWithLogitsLoss (更穩定的方式)
            loss_xy = F.binary_cross_entropy_with_logits(
                pred_boxes[..., :2], 
                target_boxes[..., :2], 
                reduction='none'
            ).sum(dim=-1) # 在 x, y 維度上求和

            # 對 w, h 使用 MSELoss (它們已經是 log(w/anchor_w) 形式)
            loss_wh = F.mse_loss(
                pred_boxes[..., 2:], 
                target_boxes[..., 2:], 
                reduction='none'
            ).sum(dim=-1) # 在 w, h 維度上求和
            
            return loss_xy + loss_wh
            ##########################################################
        else:
            raise NotImplementedError(f"Box loss type '{self.type}' not implemented.")
class YOLOv3Loss(nn.Module):
    def __init__(
        self,
        # lambda_coord=1.0, # for ciou
        lambda_coord=2.0,
        lambda_obj=1.0,
        lambda_noobj=0.2,
        lambda_class=1.0,
        anchors=None,
    ):
        super().__init__()
        self.lambda_coord = lambda_coord
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_class = lambda_class

        self.mse_loss = nn.MSELoss(reduction='none')
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        self.focal_loss = FocalLoss(reduction='none')
        # self.box_loss = BoxLoss(loss_type='giou')
        self.box_loss = BoxLoss(loss_type='ciou')
        self.anchors = anchors  # List of anchor boxes per scale
    # Check for NaNs in any of the loss scalars and print which one is NaN
    
    def forward(self, predictions, targets):
        """
        predictions: list of 3 scales, each [batch, grid, grid, 75]
        targets: list of 3 scales, each [batch, grid, grid, 3, 25]
        """
        device = predictions[0].device

        total_box_loss = torch.tensor(0.0, device=device)
        total_obj_loss_pos = torch.tensor(0.0, device=device)
        total_obj_loss_neg = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)

        total_num_pos = 0
        total_num_neg = 0
        batch_size = predictions[0].size(0)

        for pred, gt, anchors in zip(predictions, targets, self.anchors):
            bsz, grid, _, num_anchors, _ = gt.shape
            # Reshape prediction: [B, H, W, 75] -> [B, H, W, 3, 25]
            pred = pred.view(bsz, grid, grid, num_anchors, -1)
            ##################YOUR CODE HERE##########################
            ##########################################################
            # --- 1. 提取預測和目標的各個部分 ---
            pred_boxes = pred[..., :4]       # 預測框 (raw logits: tx, ty, tw, th)
            pred_obj = pred[..., 4]         # 預測的信心分數 (logit)
            pred_cls = pred[..., 5:]        # 預測的類別 (logits)

            gt_boxes = gt[..., :4]          # 目標框 (encoded: tx, ty, tw, th)
            gt_obj = gt[..., 4]             # 目標信心分數 (1.0 for pos, 0.0 for neg)
            gt_cls = gt[..., 5:]            # 目標類別 (one-hot)

            # --- 2. 創建正負樣本的 MASK ---
            # obj_mask 標記了負責預測物件的 anchor
            obj_mask = (gt_obj == 1.0)
            # noobj_mask 標記了背景
            noobj_mask = (gt_obj == 0.0)

            # --- 3. 計算正負樣本數量 ---
            # 轉換為 float 以避免在 .sum() 時出現類型錯誤
            obj_mask_float = obj_mask.float()
            noobj_mask_float = noobj_mask.float()
            
            num_pos_scale = obj_mask_float.sum()
            num_neg_scale = noobj_mask_float.sum()
            
            total_num_pos += num_pos_scale
            total_num_neg += num_neg_scale

            # --- 4. 計算 Box Loss (定位損失) ---
            # 只對正樣本計算
            if num_pos_scale > 0:
                # box_loss 函數需要當前尺度的 anchors (list of tuples)
                box_loss_all = self.box_loss(pred_boxes, gt_boxes, anchors) # [bsz, grid, grid, anchors]
                # 使用 mask 篩選出正樣本的 loss 並加總
                total_box_loss += (box_loss_all * obj_mask_float).sum()

            # --- 5. 計算 Objectness Loss (信心損失) ---
            # 對正負樣本都計算，但分開加總
            
            # 正樣本信心損失 (希望 pred_obj 接近 1.0)
            if num_pos_scale > 0:
                # gt_obj[obj_mask] 都是 1.0
                loss_obj_pos = self.focal_loss(pred_obj[obj_mask], gt_obj[obj_mask]).sum()
                total_obj_loss_pos += loss_obj_pos
                
            # 負樣本信心損失 (希望 pred_obj 接近 0.0)
            if num_neg_scale > 0:
                # gt_obj[noobj_mask] 都是 0.0
                loss_obj_neg = self.focal_loss(pred_obj[noobj_mask], gt_obj[noobj_mask]).sum()
                total_obj_loss_neg += loss_obj_neg

            # --- 6. 計算 Class Loss (分類損失) ---
            # 只對正樣本計算
            if num_pos_scale > 0:
                # 對多類別使用 Focal Loss (或 BCE)
                # pred_cls[obj_mask] vs gt_cls[obj_mask]
                loss_cls = self.focal_loss(pred_cls[obj_mask], gt_cls[obj_mask]).sum()
                total_cls_loss += loss_cls
            ##########################################################
            ##########################################################
            

        pos_denom = max(total_num_pos, 1)
        neg_denom = max(total_num_neg, 1)

        total_box_loss = total_box_loss / pos_denom
        total_obj_loss = total_obj_loss_pos / pos_denom
        total_cls_loss = total_cls_loss / pos_denom
        total_noobj_loss = total_obj_loss_neg / neg_denom

        # Combined loss
        
        total_loss = (
            self.lambda_coord * total_box_loss +
            self.lambda_obj * total_obj_loss +
            self.lambda_noobj * total_noobj_loss +
            self.lambda_class * total_cls_loss
        )
        
        loss_dict = {
            'total': total_loss,
            'box': total_box_loss,
            'obj': total_obj_loss,
            'noobj': total_noobj_loss,
            'cls': total_cls_loss,
        }
        
        return loss_dict
