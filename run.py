from src.warnings import ignore_warnings
ignore_warnings()

import os
import pandas as pd

from src.params import parse_arguments
from src.utils import set_seed, clone_args
from src.splits import train_val_test_split, hold_out_set, make_splits, save_split_audit, force_into_test
from src.training_io import save_train_test_subjects, write_run_info
from src.data import build_master_table
from src.cv import get_stratify_labels, run_fold, cv_median_best_epoch, kfold_cv, print_cv_summary
from src.hypertune import create_study_from_args, run_optuna, objective, print_best, get_best_args


def main(args):
    print(f"Early stopping: patience={args.es_patience}, min_delta={args.es_min_delta}.")
    print(f"Split fractions: train={args.train_size}, val={args.val_size}, test={args.test_size}.")
    write_run_info(args.output_path, args)

    # 1) data
    df = build_master_table(args.input_path, args.data_suffix, args.targets, args.dataset, args.data_type)
    if args.exclude_sites:  # cohorts kept out as external sets: removed before any split is made
        missing = set(args.exclude_sites) - set(df["site"].astype(str))
        if missing:
            raise SystemExit(f"--exclude_sites: no scans from {sorted(missing)} (sites: {sorted(df['site'].astype(str).unique())})")
        n0 = len(df)
        df = df[~df["site"].astype(str).isin(args.exclude_sites)].reset_index(drop=True)
        print(f"Excluded {n0 - len(df)} scans from {', '.join(args.exclude_sites)}; {len(df)} scans left for train/test.")
    df_clean, stratify_labels = get_stratify_labels(df, args.stratifycvby, args.seed)

    # 'visual_read' is the only classification target; everything else is a regression
    # target (matches PETDataset/compute_total_loss, which key on this same split).
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    regression_targets = [t for t in targets if t != "visual_read"]

    reg_targets_present = bool(regression_targets) and args.loss_weight_reg > 0
    if reg_targets_present:
        if args.reg_loss == "smoothl1":
            print(f"Using SmoothL1 regression loss with beta={args.smoothl1_beta} target units.")
        elif args.reg_loss == "mse":
            print("Using MSE regression loss.")
        else:
            print(f"Using {args.reg_loss.upper()} regression loss.")

    class_targets_present = "visual_read" in targets and args.loss_weight_cls > 0 and "visual_read" in df_clean.columns
    if class_targets_present:
        n_unique = df_clean["visual_read"].dropna().nunique()
        if n_unique <= 2 and args.cls_loss == "bce":
            print("Using classification loss: BCEWithLogitsLoss (binary targets, single logit).")
        elif n_unique <= 2:
            print("Using classification loss: CrossEntropyLoss (binary targets, softmax over 2 logits).")
        else:
            print("Using classification loss: CrossEntropyLoss (multiclass targets).")

    use_validation_split = args.val_size > 0

    if use_validation_split:
        train_idx, val_idx, test_idx = train_val_test_split(
            df_clean,
            stratify_labels,
            subject_col=args.samesubject_col,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            seed=args.seed,
        )
        df_train = df_clean.iloc[train_idx].reset_index(drop=True)
        df_test = df_clean.iloc[test_idx].reset_index(drop=True)
        df_val = df_clean.iloc[val_idx].reset_index(drop=True)
    else:
        train_idx, test_idx = hold_out_set(
            df_clean,
            stratify_labels,
            subject_col=args.samesubject_col,
            test_size=args.test_size,
            seed=args.seed,
        )
        df_train = df_clean.iloc[train_idx].reset_index(drop=True)
        df_test = df_clean.iloc[test_idx].reset_index(drop=True)
        # empty dataframe for downstream code
        df_val = df_clean.iloc[:0].copy()
    
    if args.force_test_ids:  # chosen people (e.g. post-mortem overlap) moved into the test set after the split
        ids = pd.concat([pd.read_csv(f, dtype={"ID": str})["ID"] for f in args.force_test_ids])
        split_idx = {"training": train_idx, "testing": test_idx}
        if use_validation_split:
            split_idx["validation"] = val_idx
        split_idx = force_into_test(df_clean, split_idx, ids, subject_col=args.samesubject_col)
        train_idx, test_idx = split_idx["training"], split_idx["testing"]
        df_train = df_clean.iloc[train_idx].reset_index(drop=True)
        df_test = df_clean.iloc[test_idx].reset_index(drop=True)
        if use_validation_split:
            val_idx = split_idx["validation"]
            df_val = df_clean.iloc[val_idx].reset_index(drop=True)

    # Save the splits
    split_dir = os.path.join(args.output_path, 'splits')
    os.makedirs(split_dir, exist_ok=True)
    save_train_test_subjects(df_train, df_test, split_dir)
    if use_validation_split:
        df_val.to_csv(os.path.join(split_dir, 'val_subjects.csv'), index=False)
        save_split_audit(
            df_clean,
            {"training": train_idx, "validation": val_idx, "testing": test_idx},
            stratify_labels,
            split_dir,
            subject_col=args.samesubject_col,
        )
    else:
        save_split_audit(
            df_clean,
            {"training": train_idx, "testing": test_idx},
            stratify_labels,
            split_dir,
            subject_col=args.samesubject_col,
        )

    # Print dataset counts (for each site)
    if 'dataset' in df_train.columns: 
        print('train:', df_train['dataset'].value_counts(), 
              '\nval:', df_val['dataset'].value_counts() if use_validation_split else 'not used',
              '\ntest:', df_test['dataset'].value_counts())
    _, stratify_labels_train = get_stratify_labels(df_train, args.stratifycvby, args.seed)

    metrics_test = None
    df_result_test = None

    # 2) tuning, cv, or direct training
    if args.tune: # option 1: hyperparameter tuning with nested CV
        # --- Hyperparameter Tuning ---
        print('Running Hyperparameter tuning...')
        splits = make_splits(df_train, stratify_labels_train, args.n_splits, args.seed)
        # to save the splits
        study  = create_study_from_args(args)
        study  = run_optuna(study, objective, args, df_train, splits, args.model)
        print_best(study)

        # Retrain with best params (full epochs) on df_train and evaluate ONCE on df_test
        best_args = get_best_args(args, study, out_subdir="best_params")
        E_final = cv_median_best_epoch(df_train, stratify_labels_train, best_args)
        print(f"Final retrain epochs (median best_epoch across folds): {E_final}")
        best_args_fixed = clone_args(best_args, epochs=E_final)
        print("\nRetraining with best params on full training set…")
        print(best_args_fixed)

        print("\nRetraining on FULL TRAIN pool with fixed epochs (no early stop), then one-shot TEST eval…")
        metrics_test, df_result_test = run_fold(df_train, df_val, df_test, best_args_fixed, fold_name="nestedcv-outer-test")

        print(f"\nHypertune OUTER TEST: AUC={metrics_test.get('auc'):.3f} "
              f"ACC={metrics_test.get('acc'):.3f} MAE={metrics_test.get('mae'):.2f} "
              f"RMSE={metrics_test.get('rmse'):.2f} R2={metrics_test.get('r2'):.3f}")

    elif args.run_kfold_cv: # option 2: k-fold CV without hyperparameter tuning
        print(f'Running {args.n_splits}-fold cross-validation on training pool…')
        # Run k-fold CV (per-fold metrics written to <output_path>/metrics.csv).
        kfold_cv(df_train, stratify_labels_train, args)
        
        # Print CV summary
        print_cv_summary(args.output_path)

    else: # option 3: direct train/val/test (single split)
        if use_validation_split:
            print('Direct training with validation and test split…')
            metrics_test, df_result_test = run_fold(df_train, df_val, df_test, args, fold_name="train-val-test")
            print(f"\nTest set: AUC={metrics_test.get('auc'):.3f} "
                  f"ACC={metrics_test.get('acc'):.3f} MAE={metrics_test.get('mae'):.2f} "
                  f"RMSE={metrics_test.get('rmse'):.2f} R2={metrics_test.get('r2'):.3f}")
        else:
            print('Direct training with train/test split only…')
            metrics_test, df_result_test = run_fold(df_train, df_val, df_test, args, fold_name="train-test-split")
            print(f"\nTrain/test split: AUC={metrics_test.get('auc'):.3f} "
                  f"ACC={metrics_test.get('acc'):.3f} MAE={metrics_test.get('mae'):.2f} "
                  f"RMSE={metrics_test.get('rmse'):.2f} R2={metrics_test.get('r2'):.3f}")

    # Save Results (skip for CV since kfold_cv handles its own saving)
    if metrics_test is not None and df_result_test is not None:
        evaluation_folder = os.path.join(args.output_path, 'evaluation', args.dataset)
        os.makedirs(evaluation_folder, exist_ok=True)
        df_result_test.to_csv(os.path.join(evaluation_folder, f'Eval_{args.dataset}_results.csv'), index=False)
        pd.DataFrame([metrics_test]).to_csv(os.path.join(evaluation_folder, f'Eval_{args.dataset}_metrics.csv'), index=False)
    
    print('DONE!')


if __name__ == "__main__":
    args = parse_arguments()
    print(args)
    #args.device = get_device(force_cpu=True)
    print("Using device:", args.device)

    set_seed(args.seed if args.train_seed is None else args.train_seed)

    main(args)
