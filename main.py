"""Train and evaluate MBFGNK using previously prepared multimodal inputs."""
import argparse
import json
from pathlib import Path
from scripts.input_paths import check_feature_paths


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--esm2-dir', type=Path, required=True, help='ESM2 feature CSV root')
    parser.add_argument('--prott5-dir', type=Path, required=True, help='ProtT5 feature CSV root')
    parser.add_argument('--graph-dir', type=Path, required=True, help='Structural graph .pt root')
    parser.add_argument('--hyper-dir', type=Path, required=True, help='Physicochemical hypergraph .pt root')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'outputs' / 'MBFGNK')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers; use 0 for a single-process run')
    parser.add_argument('--check-inputs', action='store_true', help='Check filenames only; do not import PyTorch or start training')
    return parser, parser.parse_args()


def run_training(args):
    import os
    import time
    import glob
    import warnings
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, Subset
    from sklearn.model_selection import StratifiedKFold
    from tqdm import tqdm
    from scripts.models import MBFGNK
    from scripts.tool_model_tt import train_one_fold
    from scripts.tool_lossAAmetrics import compute_metrics, evaluate_ensemble_voting, evaluate_model
    from scripts.tool_dataset import set_seed, get_clean_id, MultimodalPeptideDataset, collate_fn, worker_init_fn, get_random_samples

    warnings.filterwarnings("ignore")
    ESM2_DIR = str(args.esm2_dir)
    PROTT5_DIR = str(args.prott5_dir)
    GRAPH_DIR = str(args.graph_dir)
    HYPER_DIR = str(args.hyper_dir)
    OUT_DIR = str(args.output_dir)
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    set_seed(42)
    start_time = time.time()

    # ====================== 数据集 ======================
    train_pos_f = sorted(glob.glob(os.path.join(GRAPH_DIR, "train_pos", "*.pt")))
    train_neg_f = sorted(glob.glob(os.path.join(GRAPH_DIR, "train_neg", "*.pt")))
    test_pos_f = sorted(glob.glob(os.path.join(GRAPH_DIR, "test_pos", "*.pt")))
    test_neg_f = sorted(glob.glob(os.path.join(GRAPH_DIR, "test_neg", "*.pt")))

    train_ids = [get_clean_id(f) for f in train_pos_f + train_neg_f]
    test_ids = [get_clean_id(f) for f in test_pos_f + test_neg_f]
    train_labels = [1] * len(train_pos_f) + [0] * len(train_neg_f)
    test_labels = [1] * len(test_pos_f) + [0] * len(test_neg_f)

    # train_ids, train_labels = get_random_samples(train_ids, train_labels, 200)
    # test_ids, test_labels = get_random_samples(test_ids, test_labels, 50)

    train_set = MultimodalPeptideDataset(ESM2_DIR, PROTT5_DIR, GRAPH_DIR, HYPER_DIR, train_ids, train_labels, use_hyper=True, key_folder="train")
    test_set = MultimodalPeptideDataset(ESM2_DIR, PROTT5_DIR, GRAPH_DIR, HYPER_DIR, test_ids, test_labels, use_hyper=True, key_folder="test")

    labels = [int(s['y'].item()) for s in train_set.samples]
    print(f"\nTrain samples: {len(train_set)} | Test samples: {len(test_set)}\n")

    # ====================== 5-Fold ======================
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_folds_best_metrics = []
    test_probs_matrix = []
    test_true_labels = None

    for fold, (t_idx, v_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), 1):
        print(f"\n===== Fold {fold}/5 =====")

        # t_loader = DataLoader(Subset(train_set, t_idx), batch_size=128, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=True)
        # v_loader = DataLoader(Subset(train_set, v_idx), batch_size=128, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
        # te_loader = DataLoader(test_set, batch_size=128, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)

        t_loader = DataLoader(Subset(train_set, t_idx), batch_size=128, shuffle=True, collate_fn=collate_fn, num_workers=args.num_workers, worker_init_fn=worker_init_fn, pin_memory=True)
        v_loader = DataLoader(Subset(train_set, v_idx), batch_size=128, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers, worker_init_fn=worker_init_fn, pin_memory=True)
        te_loader = DataLoader(test_set, batch_size=128, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers, worker_init_fn=worker_init_fn, pin_memory=True)
    
        model = MBFGNK().to(device)

        val_m, best_model = train_one_fold(model, t_loader, v_loader, device, compute_metrics, fold)
        test_m, te_probs, te_ys = evaluate_model(best_model, te_loader, device, compute_metrics, fold)

        torch.save(best_model.state_dict(), os.path.join(OUT_DIR, f"fold{fold}_best.pth"))
        print(f"Fold {fold} Test - AUC: {test_m.get('auc',0):.4f} MCC: {test_m.get('mcc',0):.4f} Score: {test_m.get('score',0):.4f}")

        test_m_dict = {"test_" + k: v for k, v in test_m.items()}
        val_m_dict = {"val_" + k: v for k, v in val_m.items()}
        best_fold_info = {'Fold': fold, **test_m_dict, **val_m_dict}
        all_folds_best_metrics.append(best_fold_info)

        test_probs_matrix.append(te_probs)
        if test_true_labels is None:
            test_true_labels = te_ys

    # ====================== Ensemble ======================
    print("\n" + "="*60)
    print("Starting Ensemble Voting...")
    print("="*60)

    test_probs_matrix = np.array(test_probs_matrix)
    ensemble_rows = evaluate_ensemble_voting(test_probs_matrix, test_true_labels, compute_metrics)

    df_metrics = pd.DataFrame(all_folds_best_metrics)

    mean_row = df_metrics.mean(numeric_only=True).to_frame().T
    std_row = df_metrics.std(numeric_only=True).to_frame().T
    mean_row['Fold'] = 'mean'
    std_row['Fold'] = 'std'
    df_metrics = pd.concat([df_metrics, mean_row, std_row])

    df_metrics = pd.concat([df_metrics, pd.DataFrame(ensemble_rows)], ignore_index=True)


    summary_path = os.path.join(OUT_DIR, "cv_metrics_summary_test_full.csv")
    df_metrics.to_csv(summary_path, index=False)
    print(f"Final results saved to: {summary_path}")



def main():
    parser, args = parse_args()
    if args.num_workers < 0:
        parser.error('--num-workers must be nonnegative')
    try:
        report = check_feature_paths(args.esm2_dir, args.prott5_dir, args.graph_dir, args.hyper_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.check_inputs:
        print(json.dumps(report, indent=2))
        return
    run_training(args)


if __name__ == '__main__':
    main()
