"""Rules the code must always keep, each checked on its own in a second or two.

Run: pytest -m "not slow"   (these only; the full pipeline comparison is tests/test_pipeline_golden.py)
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.checkpoints import load_best_checkpoint, save_checkpoint
from src.cv import get_stratify_labels
from src.data import PETDataset, get_train_val_loaders
from src.model_factory import build_model_from_args, classifier_out_dim
from src.splits import force_into_test, hold_out_set, make_splits, train_val_test_split
from src.train import compute_metrics, compute_total_loss, inference
from tests.fake_data import DATA_TYPE


def demo(n=90, scans_per_subject=1, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"ID": np.arange(n), "sID": np.arange(n) // scans_per_subject,
                      "site": np.resize(["ADNI", "NACC", "A4"], n), "visual_read": np.resize([0, 0, 1], n),
                      "age": rng.normal(72, 7, n).round(1)})
    return d


def model_args(pool="attention", cls_loss="softmax", widths=(8, 16, 32, 64)):
    return SimpleNamespace(model="CNN3D", dropout=0.3, input_cl=None, extra_global_feats=None, resume="",
                           cls_loss=cls_loss, model_kwargs=json.dumps({"pool": pool, "widths": list(widths)}))


# ---------------------------------------------------------------- splits: no leakage, stratified, repeatable

def test_hold_out_split_has_no_overlap_and_covers_everything():
    d = demo()
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    train, test = hold_out_set(d, labels, subject_col=None, test_size=0.2, seed=42)
    assert set(train).isdisjoint(test)
    assert sorted([*train, *test]) == list(range(len(d)))
    assert len(test) == pytest.approx(0.2 * len(d), abs=2)


def test_scans_of_one_subject_stay_together():
    d = demo(n=120, scans_per_subject=2)          # two scans per person
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    train, test = hold_out_set(d, labels, subject_col="sID", test_size=0.2, seed=42)
    assert set(d.loc[train, "sID"]).isdisjoint(d.loc[test, "sID"])


def test_split_keeps_the_read_positive_share():
    d = demo(n=300)
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    train, test = hold_out_set(d, labels, subject_col=None, test_size=0.2, seed=42)
    assert d.loc[test, "visual_read"].mean() == pytest.approx(d["visual_read"].mean(), abs=0.02)
    for site in d["site"].unique():                # every cohort in the test set, in proportion
        assert (d.loc[test, "site"] == site).mean() == pytest.approx(1 / 3, abs=0.03)


def test_same_seed_same_split_other_seed_other_split():
    d = demo()
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    a = hold_out_set(d, labels, subject_col=None, test_size=0.2, seed=42)[1]
    b = hold_out_set(d, labels, subject_col=None, test_size=0.2, seed=42)[1]
    c = hold_out_set(d, labels, subject_col=None, test_size=0.2, seed=7)[1]
    assert np.array_equal(a, b) and not np.array_equal(np.sort(a), np.sort(c))


def test_three_way_split_is_disjoint():
    d = demo(n=200)
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    tr, va, te = train_val_test_split(d, labels, subject_col=None, train_size=0.64, val_size=0.16, test_size=0.2, seed=42)
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    assert len(tr) + len(va) + len(te) == len(d)


def test_cv_folds_use_every_scan_once_for_validation():
    d = demo()
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    folds = make_splits(d, labels, n_splits=5, seed=42)
    val = np.concatenate([v for _, v in folds])
    assert sorted(val) == list(range(len(d)))
    for tr, v in folds:
        assert set(tr).isdisjoint(v)


def test_forced_test_people_move_to_test_and_everyone_else_stays():
    d = demo(n=120, scans_per_subject=2)          # two scans per person: both must move
    _, labels = get_stratify_labels(d, "site,visual_read", seed=42)
    train, test = hold_out_set(d, labels, subject_col="sID", test_size=0.2, seed=42)
    chosen = d.loc[train[:6], "ID"].astype(str).tolist() + ["not-in-data"]   # first scan of a few training people
    new = force_into_test(d, {"training": train, "testing": test}, chosen, subject_col="sID")
    moved_people = set(d.loc[d["ID"].astype(str).isin(chosen), "sID"])
    assert moved_people <= set(d.loc[new["testing"], "sID"])                       # all their scans in test
    assert set(d.loc[new["training"], "sID"]).isdisjoint(d.loc[new["testing"], "sID"])
    assert set(test) <= set(new["testing"])                                         # the old test set stays
    assert set(new["training"]) == set(train) - set(d.index[d["sID"].isin(moved_people)])  # nobody else moves
    assert sorted([*new["training"], *new["testing"]]) == list(range(len(d)))


# ---------------------------------------------------------------- loss: which loss for which target

def _out(n=4, c=2):
    torch.manual_seed(0)
    return torch.randn(n, c)


def test_softmax_head_uses_cross_entropy():
    logit, y = _out(4, 2), torch.tensor([[0.], [1.], [1.], [0.]])
    loss, _ = compute_total_loss(None, None, y, torch.full((4, 1), float("nan")), None, 1.0, 1.0, "smoothl1", 0.2,
                                 torch.ones(4), out=logit)
    assert loss.item() == pytest.approx(F.cross_entropy(logit, y.squeeze(1).long()).item(), rel=1e-6)


def test_single_logit_head_uses_bce():
    logit, y = _out(4, 1), torch.tensor([[0.], [1.], [1.], [0.]])
    loss, _ = compute_total_loss(None, None, y, torch.full((4, 1), float("nan")), None, 1.0, 1.0, "smoothl1", 0.2,
                                 torch.ones(4), out=logit)
    assert loss.item() == pytest.approx(F.binary_cross_entropy_with_logits(logit.squeeze(1), y.squeeze(1)).item(), rel=1e-6)


@pytest.mark.parametrize("reg_loss", ["smoothl1", "mse"])
def test_suvr_targets_use_the_regression_loss(reg_loss):
    pred, y = _out(4, 4), torch.rand(4, 4) + 1        # four regional SUVRs
    loss, _ = compute_total_loss(None, None, torch.full((4, 1), float("nan")), y, None, 1.0, 1.0, reg_loss, 0.2,
                                 torch.ones(4), out={"cent": pred})
    ref = F.mse_loss(pred, y) if reg_loss == "mse" else F.smooth_l1_loss(pred, y, beta=0.2)
    assert loss.item() == pytest.approx(ref.item(), rel=1e-6)


def test_head_size_follows_the_loss_choice():
    assert classifier_out_dim(2, "softmax") == 2
    assert classifier_out_dim(2, "bce") == 1
    assert classifier_out_dim(3, "bce") == 3        # more than two classes: always softmax


# ---------------------------------------------------------------- 0.5 cut-off and metrics

class _FixedModel(torch.nn.Module):
    """Returns logits that give the probability stored for each scan (softmax over two logits)."""
    def __init__(self, probs):
        super().__init__()
        self.probs = probs

    def forward(self, x, extra=None):
        p = self.probs[x.flatten(1)[:, 0].long()]
        return torch.stack([torch.zeros_like(p), torch.log(p / (1 - p))], dim=1)


def test_model_positive_means_probability_above_0_5():
    probs = torch.tensor([0.2, 0.49, 0.51, 0.9, 0.7, 0.3])
    reads = [0, 0, 1, 1, 0, 1]
    data = [(torch.full((1, 2, 2, 2), float(i)), torch.tensor([float(r)]), torch.tensor([float("nan")]),
             torch.tensor([float("nan")]), i) for i, r in enumerate(reads)]
    loader = torch.utils.data.DataLoader(data, batch_size=3)
    metrics, df = inference(_FixedModel(probs), loader, torch.device("cpu"), decision_threshold=0.5)
    assert df["prob"].round(4).tolist() == pytest.approx(probs.tolist(), abs=1e-4)
    assert df["pred"].tolist() == [0, 0, 1, 1, 1, 0]
    assert metrics["auc"] == pytest.approx(roc_auc_score(reads, probs.numpy()))
    assert metrics["acc"] == pytest.approx(4 / 6)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 50)
    p = np.clip(y * 0.4 + rng.random(50) * 0.6, 0, 1)
    m = compute_metrics([y], [(p > 0.5).astype(int)], [p], True, [], [], False)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["acc"] == pytest.approx(((p > 0.5) == y).mean())


# ---------------------------------------------------------------- model and checkpoints

@pytest.mark.parametrize("pool", ["avg", "attention"])
def test_model_gives_two_logits_per_scan(pool):
    model = build_model_from_args(model_args(pool), n_classes=2)
    out = model(torch.rand(3, 1, 16, 16, 16), extra=torch.full((3, 1), float("nan")))
    assert out.shape == (3, 2)


def test_checkpoint_round_trip_gives_identical_predictions(tmp_path):
    torch.manual_seed(0)
    a = build_model_from_args(model_args(), n_classes=2).eval()
    save_checkpoint(a, str(tmp_path / "ckpt" / "best.pt"))
    b = load_best_checkpoint(build_model_from_args(model_args(), n_classes=2).eval(), str(tmp_path / "ckpt" / "best.pt"), "cpu")
    x = torch.rand(2, 1, 16, 16, 16)
    assert torch.equal(a(x, extra=None), b(x, extra=None))


def test_checkpoint_refuses_a_different_architecture(tmp_path):
    save_checkpoint(build_model_from_args(model_args("attention"), n_classes=2), str(tmp_path / "att.pt"))
    with pytest.raises(RuntimeError, match="does not fit"):
        load_best_checkpoint(build_model_from_args(model_args("avg"), n_classes=2), str(tmp_path / "att.pt"), "cpu")


def test_model_can_learn_a_tiny_dataset(fake_data):
    """Overfit 8 scans: if the loss can't get near zero, something in model/loss/optimiser is broken."""
    torch.manual_seed(0)
    table = pd.read_csv(fake_data / "demo.csv").iloc[:8]
    ds = PETDataset(table, None, "visual_read", data_file=fake_data / DATA_TYPE)
    x = torch.stack([ds[i][0] for i in range(8)])
    y = torch.tensor(table["visual_read"].to_numpy(), dtype=torch.long)
    model = build_model_from_args(model_args(), n_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(60):
        opt.zero_grad()
        loss = F.cross_entropy(model(x, extra=None), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


# ---------------------------------------------------------------- data: right image for each ID

def _loader_args(data, **kw):
    return SimpleNamespace(data_suffix="", input_path=str(data), data_type=DATA_TYPE, image_shape=[16, 16, 16],
                           train_repeat=1, batch_size=4, seed=42, train_seed=None, targets="visual_read",
                           input_cl=None, extra_global_feats=None, num_workers=0, balance_sampling_by="",
                           rot_aug_deg=None, **kw)


def test_input_path_is_the_data_folder_and_ids_find_their_images(fake_data):
    """data_file = <input_path>/<data_type>; scan ID n is item n % batch of tau_batch_{n // batch}.pt."""
    table = pd.read_csv(fake_data / "demo.csv").iloc[[0, 7, 8, 21]]      # across batch boundaries
    _, dl = get_train_val_loaders(table, table, _loader_args(fake_data))
    x, y, _, _, ids = next(iter(dl))
    for i, scan_id in enumerate(ids.tolist()):
        batch = torch.load(fake_data / DATA_TYPE / f"tau_batch_{scan_id // 8:03d}.pt")
        assert torch.equal(x[i, 0], batch[scan_id % 8])
    assert y.squeeze(1).tolist() == table["visual_read"].astype(float).tolist()


def test_augmentation_only_mirrors_left_right(fake_data):
    table = pd.read_csv(fake_data / "demo.csv").iloc[:1]
    plain = PETDataset(table, None, "visual_read", data_file=fake_data / DATA_TYPE)[0][0]
    aug = PETDataset(table, None, "visual_read", data_file=fake_data / DATA_TYPE, augment=True)
    seen = set()
    for seed in range(20):
        torch.manual_seed(seed)
        x = aug[0][0]
        if torch.equal(x, plain):
            seen.add("as is")
        elif torch.equal(x, torch.flip(plain, dims=[1])):   # dim 1 of [C, D, H, W] = left-right
            seen.add("mirrored")
        else:
            pytest.fail("augmentation changed the image in some other way than a left-right mirror")
    assert seen == {"as is", "mirrored"}


def test_new_runs_land_in_the_results_layout():
    from src.params import default_run_name
    a = SimpleNamespace(targets="visual_read", model_name_extra="visual-read-final-17-attention", tune=False,
                        dataset="Gothenburg", input_cl=None, data_type="tau_T1MNI_pts", output_date_time="20261104_160037")
    assert default_run_name(a, "2split80-20") == "visual_read/experiments/tau_T1MNI_pts/final-17-attention_20261104_160037"
    s = SimpleNamespace(targets="MetaTemporal,MesialTemporal", model_name_extra="", tune=True, dataset="Gothenburg",
                        input_cl="CL", data_type="tau_raw", output_date_time="20260512_222544")
    assert default_run_name(s, "hypertune-optuna-60trials") == \
        "suvr/experiments/tau_raw/hypertune-optuna-60trials-input-CL_20260512_222544"


def test_old_run_names_get_short_names_in_the_right_folder():
    from scripts.reorganize_results import new_place
    long = "tau_raw_2mm_pts_Gothenburg_CNN3D_visual_read_2split80-20_stratify-site,visual_read_visual-read-final-28-seed7_20261103_151347"
    assert new_place(long) == "visual_read/experiments/tau_raw_2mm_pts/final-28-seed7_20261103_151347"
    frozen = "tau_T1MNI_pts_Gothenburg_CNN3D_visual_read_2split80-20_stratify-site,visual_read_visual-read-final-17-attention_20261104_160037"
    assert new_place(frozen) == "visual_read/thesis_models/tau_T1MNI_pts-final-17-attention_20261104_160037"
    suvr = ("final-tau_raw_Gothenburg_CNN3D_MetaTemporal,MesialTemporal,Frontal,TemporoParietal_2split80-20_"
            "stratify-site,Universal_mse-final-47_20260512_222544")
    assert new_place(suvr) == "suvr/thesis_models/mse-final-47_20260512_222544"
    assert new_place("tau_template_pts-attention-main-final") == "visual_read/thesis_models/tau_template_pts-attention-main-final"
    assert new_place("cv_oof_comparison") == "comparisons/cv_oof_comparison"
    assert new_place("voxelwise") == "checks/voxelwise"
    assert new_place("fda_regions") is None and new_place("some_unknown_folder") is None
