# Backup code gốc trước khi cải tiến (2026-05-26)
# Updated 2026-05-27: SCE Loss → GCE Loss (noise-type agnostic)

## Để rollback, thay nội dung file tương ứng bằng code gốc bên dưới.

---

## 1. dataset.py — CIFAR-10 trans_train gốc (lines 18-24)

```python
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])],
        )
```

---

## 2. local_training.py — Loss function gốc

### Không có class SCELoss (xóa class SCELoss nếu rollback)

### Line 56 gốc (trong `LocalUpdate.__init__`):
```python
        self.loss_func = nn.CrossEntropyLoss()
```

---

## 3. main_logging.py — Các thay đổi cần rollback

### Line 55: cudnn.benchmark gốc
```python
    torch.backends.cudnn.benchmark = True
```

### Lines 326-327: EMA alpha gốc (thêm lại dòng ema_alpha)
```python
            prev_acc = 0
            ema_alpha = 0.5  # Improvement 7: EMA blending factor (50% old, 50% new)
            for iteration in tqdm(range(args.rounds1), file=sys.stdout):

                path = "stage_2_iteration_%d"%(iteration)
```

### Stage 2 update_weights: Bỏ `lr=current_lr` (3 chỗ)
- `mu=0, conf = 1 - ...` (clean client)
- `mu=mu_list[idx], conf = 1- ...` (noisy client)  
- `mu=0, conf = 1- ...` (else)

### EMA block gốc (thay cho `netglob.load_state_dict(copy.deepcopy(w_glob))`):
```python
                # Improvement 7: EMA update — smooth model weights to reduce oscillation
                w_ema = copy.deepcopy(netglob.state_dict())
                for key in w_ema:
                    w_ema[key] = ema_alpha * w_ema[key].float() + (1 - ema_alpha) * w_glob[key].float()
                    w_ema[key] = w_ema[key].to(netglob.state_dict()[key].dtype)
                netglob.load_state_dict(w_ema)
                acc_t_current = globaltest(copy.deepcopy(netglob).to(args.device), dataset_test, args)
                if best_acc < acc_t_current:
                    best_acc = acc_t_current
                    best_netglob.load_state_dict(copy.deepcopy(netglob.state_dict()))  # Save EMA state
                if args.dynamic_confidence:
                    if acc_t_current > prev_acc:
                        args.confidence_thres *= (1 - args.lambda_conf)
                    else:
                        args.confidence_thres *= (1 + args.lambda_conf)
                    args.confidence_thres = max(0.2, min(args.confidence_thres, 0.9))
                prev_acc = acc_t_current
                #    
                f_acc.write("stage 2 iteration %d | client %s | acc: %.4f | best acc: %.4f | confidence threshold: %.2f \n" \
                            % (iteration, idxs_users, acc_t_current, best_acc, args.confidence_thres))
                f_acc.flush()
```
