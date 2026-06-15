#!/usr/bin/python3
#coding=utf-8
"""
MSNet-M2SNet 壁画病害分割训练
seed=28, batch=2, lr=1e-4, AdamW, patience=20, epochs=200
早停监控: disease IoU (class1_global_IoU)
"""
import os
import sys
import json
import datetime
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils import dataset_medical
from model.miccai_msnet import MSNet, LossNet


# ===================== 命令行参数 =====================
parser = argparse.ArgumentParser(description="MSNet Mural Segmentation Training")
parser.add_argument("--seed", type=int, default=28, help="random seed")
parser.add_argument("--batch_size", type=int, default=2, help="batch size")
parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
parser.add_argument("--epochs", type=int, default=200, help="training epochs")
parser.add_argument("--patience", type=int, default=20, help="early stopping patience")
parser.add_argument("--weight_decay", type=float, default=5e-4, help="weight decay")
parser.add_argument("--output_dir", type=str,
                    default="/data/home/tg100043/outputs/msnet_200e_pat20_seed28",
                    help="output directory for checkpoints and logs")
parser.add_argument("--train_path", type=str,
                    default="/data/home/tg100043/baseline/MSNet-M2SNet/data/train",
                    help="training data path")
parser.add_argument("--val_image_path", type=str,
                    default="/data/home/tg100043/baseline/MSNet-M2SNet/data/val/image",
                    help="validation image path")
parser.add_argument("--val_mask_path", type=str,
                    default="/data/home/tg100043/baseline/MSNet-M2SNet/data/val/mask",
                    help="validation mask path")
parser.add_argument("--pretrained_path", type=str,
                    default="/data/home/tg100043/baseline/MSNet-M2SNet/quanzhong/res2net50_v1b_26w_4s-3cf99910.pth",
                    help="pretrained res2net weights path")
parser.add_argument("--test_image_path", type=str,
                    default="/data/home/tg100043/baseline/MSNet-M2SNet/data/test/image",
                    help="test image path (None to skip test evaluation)")
parser.add_argument("--test_mask_path", type=str,
                    default="/data/home/tg100043/baseline/MSNet-M2SNet/data/test/mask",
                    help="test mask path")
parser.add_argument("--save_test_preds", action="store_true", default=False,
                    help="save individual test prediction masks")
args = parser.parse_args()


# ===================== 固定随机种子 =====================
SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"[Seed] Random seed fixed to {SEED}")


# ===================== 损失函数与指标 =====================
def structure_loss(pred, mask):
    weit  = 1+5*torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15)-mask)
    wbce  = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce  = (weit*wbce).sum(dim=(2,3))/weit.sum(dim=(2,3))
    pred  = torch.sigmoid(pred)
    inter = ((pred*mask)*weit).sum(dim=(2,3))
    union = ((pred+mask)*weit).sum(dim=(2,3))
    wiou  = 1-(inter+1)/(union-inter+1)
    return (wbce+wiou).mean()


def compute_disease_iou(pred, mask):
    """Compute disease IoU (class1_global_IoU)"""
    smooth = 1e-5
    pred_binary = (pred > 0.5).float()
    mask_binary = (mask > 0.5).float()
    intersection = (pred_binary * mask_binary).sum()
    union = pred_binary.sum() + mask_binary.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def compute_disease_dice(pred, mask):
    """Compute disease Dice"""
    smooth = 1e-5
    pred_binary = (pred > 0.5).float()
    mask_binary = (mask > 0.5).float()
    intersection = (pred_binary * mask_binary).sum()
    dice = (2. * intersection + smooth) / (pred_binary.sum() + mask_binary.sum() + smooth)
    return dice.item()


# ===================== 验证数据集 =====================
class ValDataset(Dataset):
    """Validation dataset using same normalization as training"""
    def __init__(self, image_root, mask_root):
        self.image_root = image_root
        self.mask_root = mask_root
        self.images = [os.path.splitext(f)[0]
                       for f in os.listdir(mask_root) if f.endswith('.png')]
        self.mean = np.array([[[124.55, 118.90, 102.94]]], dtype=np.float32)
        self.std  = np.array([[[ 56.77,  55.97,  57.50]]], dtype=np.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        import cv2
        name = self.images[idx]
        image = cv2.imread(os.path.join(self.image_root, name + '.png'))[:,:,::-1].astype(np.float32)
        mask  = cv2.imread(os.path.join(self.mask_root, name + '.png'), 0).astype(np.float32)
        image = ((image - self.mean) / self.std).astype(np.float32)
        mask  = (mask / 255.0).astype(np.float32)
        image = cv2.resize(image, dsize=(352, 352), interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  dsize=(352, 352), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        mask  = torch.from_numpy(mask).unsqueeze(0).float()
        return image, mask


# ===================== 验证函数 =====================
def validate(net, val_loader, use_fp16):
    """Run validation and return (disease IoU, disease Dice, TP, FP, FN)"""
    net.eval()
    iou_scores = []
    dice_scores = []
    total_tp, total_fp, total_fn = 0, 0, 0
    with torch.no_grad():
        for image, mask in val_loader:
            image, mask = image.cuda().float(), mask.cuda().float()
            with autocast('cuda', enabled=use_fp16):
                output = net(image)
            pred = torch.sigmoid(output)
            if pred.shape[2:] != mask.shape[2:]:
                pred = F.interpolate(pred, size=mask.shape[2:], mode='bilinear', align_corners=False)
            for b in range(image.size(0)):
                iou_scores.append(compute_disease_iou(pred[b:b+1], mask[b:b+1]))
                dice_scores.append(compute_disease_dice(pred[b:b+1], mask[b:b+1]))
                # Confusion matrix
                pb = (pred[b:b+1] > 0.5).float()
                mb = (mask[b:b+1] > 0.5).float()
                total_tp += int((pb * mb).sum())
                total_fp += int((pb * (1 - mb)).sum())
                total_fn += int(((1 - pb) * mb).sum())
    net.train()
    mean_iou = np.mean(iou_scores) if iou_scores else 0.0
    mean_dice = np.mean(dice_scores) if dice_scores else 0.0
    return mean_iou, mean_dice, total_tp, total_fp, total_fn


# ===================== 测试评估函数 =====================
def test_and_evaluate(net, test_image_path, test_mask_path, output_dir, use_fp16, save_preds=False):
    """Test set evaluation: inference + metrics (IoU, Dice, Precision, Recall)"""
    import cv2 as _cv2
    pred_dir = os.path.join(output_dir, 'test_predictions')
    if save_preds:
        os.makedirs(pred_dir, exist_ok=True)

    test_images = sorted([
        f for f in os.listdir(test_mask_path) if f.endswith('.png')
    ])
    if not test_images:
        print("[Test] No test images found, skipping test evaluation.")
        return None

    mean = np.array([[[124.55, 118.90, 102.94]]], dtype=np.float32)
    std  = np.array([[[ 56.77,  55.97,  57.50]]], dtype=np.float32)

    net.eval()
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0
    per_sample_iou = []
    per_sample_dice = []

    print(f"[Test] Evaluating on {len(test_images)} test images...")
    for idx, fname in enumerate(test_images):
        name = os.path.splitext(fname)[0]
        # Load & preprocess image
        img = _cv2.imread(os.path.join(test_image_path, fname))[:,:,::-1].astype(np.float32)
        msk = _cv2.imread(os.path.join(test_mask_path, fname), 0).astype(np.float32)
        img = ((img - mean) / std).astype(np.float32)
        msk = (msk / 255.0).astype(np.float32)
        # Resize to model input size
        H, W = msk.shape
        img = _cv2.resize(img, dsize=(352, 352), interpolation=_cv2.INTER_LINEAR)
        msk_resized = _cv2.resize(msk, dsize=(352, 352), interpolation=_cv2.INTER_LINEAR)

        img_t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).cuda()
        with torch.no_grad():
            with autocast('cuda', enabled=use_fp16):
                out = net(img_t)
        pred = torch.sigmoid(out).squeeze().cpu().numpy()
        # Resize back to original size
        pred = _cv2.resize(pred, dsize=(W, H), interpolation=_cv2.INTER_LINEAR)
        pred_bin = (pred > 0.5).astype(np.float32)
        msk_bin = (msk > 0.5).astype(np.float32)

        # Per-sample metrics
        smooth = 1e-5
        inter = (pred_bin * msk_bin).sum()
        union = pred_bin.sum() + msk_bin.sum() - inter
        iou = (inter + smooth) / (union + smooth)
        dice = (2. * inter + smooth) / (pred_bin.sum() + msk_bin.sum() + smooth)
        per_sample_iou.append(float(iou))
        per_sample_dice.append(float(dice))

        # Accumulate confusion matrix
        total_tp += int(inter)
        total_fp += int(pred_bin.sum() - inter)
        total_fn += int(msk_bin.sum() - inter)

        # Save prediction
        if save_preds:
            _cv2.imwrite(os.path.join(pred_dir, fname), (pred_bin * 255).astype(np.uint8))

        if (idx + 1) % 50 == 0:
            print(f"  [Test] {idx+1}/{len(test_images)} | IoU={iou:.4f} Dice={dice:.4f}")

    # ---- Global metrics (accumulated TP/FP/FN) ----
    smooth = 1e-5
    global_iou = (total_tp + smooth) / (total_tp + total_fp + total_fn + smooth)
    global_dice = (2. * total_tp + smooth) / (2. * total_tp + total_fp + total_fn + smooth)
    global_precision = (total_tp + smooth) / (total_tp + total_fp + smooth)
    global_recall = (total_tp + smooth) / (total_tp + total_fn + smooth)

    # ---- Per-sample average metrics ----
    avg_iou = np.mean(per_sample_iou)
    avg_dice = np.mean(per_sample_dice)

    test_results = {
        "test_samples": len(test_images),
        "global_IoU": round(float(global_iou), 6),
        "global_Dice": round(float(global_dice), 6),
        "global_Precision": round(float(global_precision), 6),
        "global_Recall": round(float(global_recall), 6),
        "per_sample_avg_IoU": round(float(avg_iou), 6),
        "per_sample_avg_Dice": round(float(avg_dice), 6),
        "TP": int(total_tp),
        "FP": int(total_fp),
        "FN": int(total_fn),
    }
    with open(os.path.join(output_dir, 'test_metrics.json'), 'w') as f:
        json.dump(test_results, f, indent=2)

    print("=" * 60)
    print("[Test Results]")
    print(f"  Samples:         {len(test_images)}")
    print(f"  Global IoU:      {global_iou:.6f}")
    print(f"  Global Dice:     {global_dice:.6f}")
    print(f"  Global Precision:{global_precision:.6f}")
    print(f"  Global Recall:   {global_recall:.6f}")
    print(f"  Per-sample avg IoU:  {avg_iou:.6f}")
    print(f"  Per-sample avg Dice: {avg_dice:.6f}")
    print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"  Results saved to: {os.path.join(output_dir, 'test_metrics.json')}")
    if save_preds:
        print(f"  Predictions saved to: {pred_dir}")
    print("=" * 60)

    net.train()
    return test_results


# ===================== 主训练函数 =====================
def main():
    # ---- 创建输出目录 ----
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 打印配置 ----
    print("=" * 60)
    print(f"[Config] seed={args.seed}, batch_size={args.batch_size}, lr={args.lr}")
    print(f"[Config] epochs={args.epochs}, patience={args.patience}")
    print(f"[Config] optimizer=AdamW, weight_decay={args.weight_decay}")
    print(f"[Config] train_path={args.train_path}")
    print(f"[Config] val_image_path={args.val_image_path}")
    print(f"[Config] val_mask_path={args.val_mask_path}")
    print(f"[Config] output_dir={args.output_dir}")
    print(f"[Config] pretrained_path={args.pretrained_path}")
    print(f"[Config] hostname={os.uname().nodename}")
    print("=" * 60)

    use_fp16 = True
    scaler = GradScaler('cuda', enabled=use_fp16)

    # ---- 数据集 ----
    cfg = dataset_medical.Config(
        datapath=args.train_path,
        savepath=args.output_dir,
        mode='train',
        batch=args.batch_size,
        lr=args.lr,
        momen=0.9,
        decay=args.weight_decay,
        epoch=args.epochs,
    )
    data = dataset_medical.Data(cfg)
    loader = DataLoader(data, collate_fn=data.collate, batch_size=cfg.batch,
                        shuffle=True, num_workers=8, pin_memory=True)

    val_dataset = ValDataset(args.val_image_path, args.val_mask_path)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4)

    print(f"[Data] Train samples: {len(data)}, Val samples: {len(val_dataset)}")
    print(f"[Data] Train batches/epoch: {len(loader)}")

    # ---- 网络 ----
    net = MSNet()
    net1 = LossNet()
    net.train(True)
    net1.eval()
    net.cuda()
    net1.cuda()
    torch.backends.cudnn.enabled = False  # res2net 与 cudnn 存在兼容性问题
    for param in net1.parameters():
        param.requires_grad = False

    # ---- 优化器: AdamW (differential LR) ----
    base, head = [], []
    for name, param in net.named_parameters():
        if 'bkbone.conv1' in name or 'bkbone.bn1' in name:
            print(f"  [Param] {name} (no decay)")
        elif 'bkbone' in name:
            base.append(param)
        else:
            head.append(param)
    optimizer = torch.optim.AdamW([
        {'params': base, 'lr': args.lr * 0.1},
        {'params': head, 'lr': args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    print(f"[Optimizer] AdamW, base_lr={args.lr*0.1:.2e}, head_lr={args.lr:.2e}")
    print(f"[Scheduler] CosineAnnealingLR, T_max={args.epochs}")

    # ---- 早停 ----
    best_iou = 0.0
    best_epoch = 0
    no_improve_count = 0
    global_step = 0

    # ---- 训练循环 ----
    for epoch in range(cfg.epoch):
        # ---- Training ----
        epoch_loss1u = 0.0
        epoch_loss2u = 0.0
        epoch_steps = 0
        for step, (image, mask) in enumerate(loader):
            image, mask = image.cuda().float(), mask.cuda().float()
            with autocast('cuda', enabled=use_fp16):
                output = net(image)
                loss2u = net1(torch.sigmoid(output), mask)
                loss1u = structure_loss(output, mask)
                loss = loss1u + 0.1 * loss2u
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            epoch_loss1u += loss1u.item()
            epoch_loss2u += loss2u.item()
            epoch_steps += 1
            if step % 10 == 0:
                print('%s | step:%d/%d/%d | lr=%.6f | loss1u=%.6f | loss2u=%.6f' % (
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    global_step, epoch+1, cfg.epoch,
                    optimizer.param_groups[1]['lr'], loss1u.item(), loss2u.item()))

        avg_loss1u = epoch_loss1u / max(epoch_steps, 1)
        avg_loss2u = epoch_loss2u / max(epoch_steps, 1)

        # ---- Validation ----
        val_iou, val_dice, val_tp, val_fp, val_fn = validate(net, val_loader, use_fp16)
        print('%s | Epoch %d/%d | Val Disease IoU: %.4f | Val Disease Dice: %.4f | Best IoU: %.4f (epoch %d) | TP=%d FP=%d FN=%d' % (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            epoch+1, cfg.epoch, val_iou, val_dice, best_iou, best_epoch,
            val_tp, val_fp, val_fn))

        # ---- Early Stopping ----
        if val_iou > best_iou:
            best_iou = val_iou
            best_epoch = epoch + 1
            no_improve_count = 0
            # Save best model
            best_path = os.path.join(args.output_dir, 'best_model.pth')
            torch.save(net.state_dict(), best_path)
            # Save best metrics
            best_metrics = {
                "epoch": best_epoch,
                "class1_global_iou": float(best_iou),
                "dice": float(val_dice),
                "tp": int(val_tp),
                "fp": int(val_fp),
                "fn": int(val_fn),
            }
            with open(os.path.join(args.output_dir, 'best_val_metrics.json'), 'w') as f:
                json.dump(best_metrics, f, indent=2)
            print('  => Best model saved (IoU: %.4f) -> %s' % (best_iou, best_path))
        else:
            no_improve_count += 1
            print('  => No improvement for %d epoch(s) (patience: %d)' % (no_improve_count, args.patience))

        # ---- LR Scheduler ----
        scheduler.step()

        # ---- Periodic save ----
        if (epoch + 1) % 50 == 0:
            torch.save(net.state_dict(), os.path.join(args.output_dir, 'model-%d.pth' % (epoch+1)))

        # ---- Early stop check ----
        if no_improve_count >= args.patience:
            print('%s | Early stopping triggered at epoch %d (best IoU: %.4f at epoch %d)' % (
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                epoch+1, best_iou, best_epoch))
            break

    # ---- Save final model ----
    torch.save(net.state_dict(), os.path.join(args.output_dir, 'model-final.pth'))

    # ---- Save training summary ----
    summary = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "optimizer": "AdamW",
        "weight_decay": args.weight_decay,
        "best_epoch": best_epoch,
        "best_class1_global_iou": float(best_iou),
        "best_val_dice": float(val_dice) if 'val_dice' in dir() else None,
    }
    with open(os.path.join(args.output_dir, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print("=" * 60)
    print('Training finished. Best Disease IoU: %.4f at epoch %d' % (best_iou, best_epoch))
    print('Best checkpoint: %s' % os.path.join(args.output_dir, 'best_model.pth'))
    print("=" * 60)

    # ---- 测试集评估 (加载最佳模型) ----
    if args.test_image_path and args.test_mask_path:
        best_ckpt = os.path.join(args.output_dir, 'best_model.pth')
        if os.path.exists(best_ckpt):
            print("\n>>> Loading best model for test evaluation: %s" % best_ckpt)
            net.load_state_dict(torch.load(best_ckpt, map_location='cuda'))
            test_and_evaluate(net, args.test_image_path, args.test_mask_path,
                            args.output_dir, use_fp16, args.save_test_preds)
        else:
            print("\n[WARN] No best_model.pth found, skipping test evaluation.")
            print("       Using final model state instead for test evaluation.")
            test_and_evaluate(net, args.test_image_path, args.test_mask_path,
                            args.output_dir, use_fp16, args.save_test_preds)


if __name__ == '__main__':
    main()
