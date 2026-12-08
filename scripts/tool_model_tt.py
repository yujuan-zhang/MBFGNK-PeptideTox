import torch
import numpy as np
from tqdm import tqdm
from .tool_lossAAmetrics import Poly1Loss
from .tool_modelwork import EMA

# ====================== train ======================
def train_one_fold(model, train_loader, val_loader, device, compute_metrics_fn, fold):
    criterion = Poly1Loss(epsilon=1.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8.2e-5, weight_decay=1.15e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=1, eta_min=5e-6)
    ema = EMA(model, decay=0.997)
    
    best_val_score = 0.0
    best_state = None
    patience, counter = 20, 0
    
    for epoch in range(800):
        
        model.train()
        total_loss = 0
        probs, labels = [], []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            logits = model(batch)

            probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
            labels.extend(batch.y.cpu().numpy())

            loss = criterion(logits, batch.y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.5)
            optimizer.step()
            ema.update()
            total_loss += loss.item()
        
        scheduler.step()
        ema.apply_shadow()
        train_metrics = compute_metrics_fn(np.array(probs), np.array(labels))
        
        model.eval()
        probs, labels = [], []
        with torch.no_grad(), torch.cuda.amp.autocast():
            for batch in val_loader:
                batch = batch.to(device)
                logits = model(batch)
                probs.extend(torch.sigmoid(logits).cpu().numpy())
                labels.extend(batch.y.cpu().numpy())

        val_metrics = compute_metrics_fn(np.array(probs), np.array(labels))
        score = val_metrics['auc'] + val_metrics['mcc']

        current_lr = optimizer.param_groups[0]['lr']
        avg_loss = total_loss / len(train_loader)
        print(f"Fold{fold} Ep{epoch+1:03d} | LR:{current_lr:.2e}, PolyLoss:{avg_loss:.4f} | Train_AUC:{train_metrics['auc']:.4f}, Train_MCC:{train_metrics['mcc']:.4f} | Val_AUC:{val_metrics['auc']:.4f}, Val_MCC:{val_metrics['mcc']:.4f} | Score: {score:.4f}")
        
        if score > best_val_score + 0.0001:
            best_val_score = score
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_val_metrics = val_metrics
            print(f" >>> New Best Score: {best_val_score:.4f} (Val_AUC:{val_metrics['auc']:.4f}, Val_MCC:{val_metrics['mcc']:.4f})")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                ema.restore()
                break
                
        ema.restore()
                
    model.load_state_dict(best_state)
    return best_val_metrics, model


def evaluate_model(model, dataloader, device, compute_metrics_fn, fold=None):

    model.eval()
    te_probs, te_ys = [], []
    with torch.no_grad(), torch.cuda.amp.autocast():
        for b in tqdm(dataloader, desc=f"Fold{fold} Test", leave=False):
            b = b.to(device)
            logits = model(b)
            te_probs.extend(torch.sigmoid(logits).cpu().numpy())
            te_ys.extend(b.y.cpu().numpy())

    test_m = compute_metrics_fn(np.array(te_probs), np.array(te_ys))

    return test_m, te_probs, te_ys