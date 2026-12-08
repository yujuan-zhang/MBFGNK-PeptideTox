import torch
import numpy as np
import torch.nn as nn
from torch.optim import LBFGS
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix, accuracy_score, f1_score, average_precision_score
import warnings
from tqdm import tqdm

# ====================== loss ======================
class Poly1Loss(nn.Module):
    def __init__(self, epsilon=1.5):
        super().__init__()
        self.epsilon = epsilon
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        pt = torch.exp(-bce)
        poly1 = bce + self.epsilon * (1 - pt)
        return poly1.mean()


def compute_metrics(probs, labels, threshold=0.5):
    probs = np.array(probs).flatten()
    labels = np.array(labels).flatten()
    
    auc = roc_auc_score(labels, probs)
    pr_auc = average_precision_score(labels, probs)

    preds = (probs >= threshold).astype(int)
    mcc = matthews_corrcoef(labels, preds)

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = sen
    
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    
    score = auc + mcc  
    
    return {
        'auc': auc,
        'mcc': mcc,
        'score': score,
        'th': threshold,
        'pr_auc': pr_auc,
        'sen': sen,
        'spe': spe,
        'acc': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# ====================== Evaluation Metrics  ======================
def compute_metrics_from_preds(preds, labels, threshold=0.5):

    preds = np.array(preds).flatten().astype(int)
    labels = np.array(labels).flatten()
    
    mcc = matthews_corrcoef(labels, preds)
    
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = sen
    
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    
    score = mcc 
    
    return {
        'auc': None,      
        'mcc': mcc,
        'score': score,
        'th': threshold,
        'pr_auc': None,
        'sen': sen,
        'spe': spe,
        'acc': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }
    

def evaluate_model(model, dataloader, device, compute_metrics_fn, fold=None):

    model.eval()
    te_probs = []
    te_ys = []

    with torch.no_grad(), torch.cuda.amp.autocast():
        for b in tqdm(dataloader, desc=f"Fold{fold} Test", leave=False):
            b = b.to(device)
            logits = model(b)
            
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            te_probs.extend(probs)
            

            te_ys.extend(b.y.cpu().numpy())

    te_probs_array = np.array(te_probs)
    te_ys_array = np.array(te_ys)

    test_m = compute_metrics_fn(te_probs_array, te_ys_array, threshold=0.5)
    
    return test_m, te_probs_array, te_ys_array

def evaluate_ensemble_voting(test_probs_matrix, test_true_labels, compute_metrics_fn):

    num_models = test_probs_matrix.shape[0]
    majority_threshold = num_models // 2 + 1
    
    # ==========================================
    # 1. Hard Voting
    # ==========================================
    hard_binary = (test_probs_matrix >= 0.5).astype(int)
    majority_votes = np.sum(hard_binary, axis=0)
    hard_vote_preds = (majority_votes >= majority_threshold).astype(int)
    
    hard_vote_metrics = compute_metrics_from_preds(hard_vote_preds, test_true_labels, threshold=0.5)

    soft_vote_probs_temp = np.mean(test_probs_matrix, axis=0)
    soft_temp_metrics = compute_metrics_fn(soft_vote_probs_temp, test_true_labels, threshold=0.5)
    hard_vote_metrics['auc'] = soft_temp_metrics['auc']
    hard_vote_metrics['pr_auc'] = soft_temp_metrics['pr_auc']

    # ==========================================
    # 2. Soft Voting
    # ==========================================
    soft_vote_probs = np.mean(test_probs_matrix, axis=0)
    soft_vote_metrics = compute_metrics_fn(soft_vote_probs, test_true_labels, threshold=0.5)


    def package_metrics(name, metrics_dict):
        row = {'Fold': name}
        metrics_keys = ['auc', 'mcc', 'score', 'pr_auc', 'sen', 'spe', 'acc', 'f1', 'precision', 'recall', 'th']
        for metric in metrics_keys:
            value = metrics_dict.get(metric)
            row[f'test_{metric}'] = value if value is not None else np.nan
        return row

    ensemble_rows = [
        package_metrics('Hard_Voting', hard_vote_metrics),
        package_metrics('Soft_Voting', soft_vote_metrics)
    ]

    return ensemble_rows