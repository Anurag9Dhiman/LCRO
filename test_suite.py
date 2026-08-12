"""Quick verification suite for LCRO codebase — run before submitting any jobs."""
import sys
import os
import tempfile
import json
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASSED = []
FAILED = []

def check(name, fn):
    try:
        fn()
        PASSED.append(name)
        print(f"  PASS  {name}")
    except Exception as e:
        FAILED.append((name, e))
        print(f"  FAIL  {name}: {e}")

# 1
def test_reproducibility():
    from src.reproducibility import set_global_seed, make_run_seed
    set_global_seed(42)
    assert make_run_seed("llama", "gsm8k", 0) == make_run_seed("llama", "gsm8k", 0)
    assert make_run_seed("llama", "gsm8k", 0) != make_run_seed("mistral", "gsm8k", 0)
check("reproducibility", test_reproducibility)

# 2
def test_logging():
    from src.logging_utils import JSONLLogger
    tmp = tempfile.mktemp(suffix=".jsonl")
    l = JSONLLogger(tmp, stage="test")
    l.info("ev", val=99, text="hello")
    l.warning("warn", code=500)
    l.close()
    lines = [json.loads(x) for x in open(tmp).read().strip().split("\n")]
    assert lines[0]["event"] == "ev" and lines[0]["val"] == 99
    assert lines[1]["event"] == "warn" and lines[1]["level"] == "WARNING"
    os.unlink(tmp)
check("logging_utils", test_logging)

# 3
def test_walltime_guard():
    from src.checkpoint_utils import WalltimeGuard
    g = WalltimeGuard("48:00:00", buffer_minutes=30)
    assert not g.should_save_and_exit()
    assert g.remaining_seconds() > 160000
    g2 = WalltimeGuard("00:00:01", buffer_minutes=1)
    assert g2.should_save_and_exit()  # 1s walltime, 1min buffer → already past
check("walltime_guard", test_walltime_guard)

# 4
def test_checkpoint_manager():
    import torch
    from src.checkpoint_utils import CheckpointManager
    with tempfile.TemporaryDirectory() as tmp_dir:
        mgr = CheckpointManager(tmp_dir, stage="test", metric_name="val_auc", metric_mode="max")
        model_state = {"weight": torch.tensor([1.0, 2.0])}
        opt_state   = {"lr": 0.001}
        path = mgr.save(100, model_state, opt_state, meta={"val_auc": 0.87, "val_loss": 0.5})
        assert os.path.exists(os.path.join(path, "model.pt"))
        assert os.path.exists(os.path.join(path, "meta.json"))
        loaded = mgr.load_latest()
        assert loaded is not None
        assert loaded["meta"]["step"] == 100
        # Test best checkpoint
        mgr.save(200, model_state, opt_state, meta={"val_auc": 0.92, "val_loss": 0.4})
        best = mgr.load_best()
        assert best["meta"]["step"] == 200
check("checkpoint_manager", test_checkpoint_manager)

# 5
def test_parse_steps():
    from src.dataset.preprocessor import parse_steps, problem_id
    # Numbered markers
    s1 = parse_steps("Step 1: Add 2+2. Step 2: Result is 4. Step 3: Done.")
    assert len(s1) >= 2, f"Expected >=2 steps, got {len(s1)}"
    # Paragraph breaks
    s2 = parse_steps("First paragraph.\n\nSecond paragraph.\n\nThird paragraph.")
    assert len(s2) >= 2
    # problem_id is 16-char hex
    pid = problem_id("What is 2+2?")
    assert len(pid) == 16 and all(c in "0123456789abcdef" for c in pid)
check("parse_steps", test_parse_steps)

# 6
def test_preference_builder():
    from src.dataset.preference_builder import build_pairs, _pair_id
    trajs = [
        {"problem_id":"x","r_logic":0.9,"r_task":1.0,"C_tau":0.85,"V_tau":0.05,"raw_text":"A","steps":["s1","s2"],"dataset":"g","model":"m"},
        {"problem_id":"x","r_logic":0.3,"r_task":0.0,"C_tau":0.25,"V_tau":0.40,"raw_text":"B","steps":["s1","s2"],"dataset":"g","model":"m"},
        {"problem_id":"x","r_logic":0.6,"r_task":1.0,"C_tau":0.60,"V_tau":0.10,"raw_text":"C","steps":["s1","s2"],"dataset":"g","model":"m"},
    ]
    margin_pairs = build_pairs(trajs, strategy="margin",    margin_threshold=0.05)
    top_bot_pair = build_pairs(trajs, strategy="top_bottom", margin_threshold=0.05)
    hard_pairs   = build_pairs(trajs, strategy="hard",       hard_pair_min_margin=0.1)
    assert len(margin_pairs) >= 1
    assert len(top_bot_pair) == 1
    assert all(p["margin"] > 0 for p in margin_pairs)
    assert all(p["chosen_r_logic"] > p["rejected_r_logic"] for p in margin_pairs)
check("preference_builder", test_preference_builder)

# 7
def test_deduplicator():
    from src.trajectory.deduplicator import trajectory_key
    assert trajectory_key("hello world") == trajectory_key("hello world")
    assert trajectory_key("hello world") != trajectory_key("Hello World")
    assert trajectory_key("") != trajectory_key(" ")
check("deduplicator", test_deduplicator)

# 8
def test_answer_extraction():
    from src.trajectory.generator import extract_answer, is_correct, normalize_answer
    # GSM8K
    assert extract_answer("Step 1: blah. #### 42", "gsm8k") == "42"
    assert extract_answer("#### 1,234",             "gsm8k") == "1234"
    assert is_correct("42", "42", "gsm8k") == 1.0
    assert is_correct("43", "42", "gsm8k") == 0.0
    # MATH
    assert extract_answer("Therefore \\boxed{x^2+1}", "math") == "x^2+1"
    # Normalization
    assert normalize_answer("  Hello. ") == "hello"
check("answer_extraction", test_answer_extraction)

# 9
def test_scorer_rewards():
    from src.verifier.scorer import _compute_consistency_scores, _compute_r_logic
    # Normal case
    C, V = _compute_consistency_scores([0.9, 0.7, 0.8, 0.5, 0.6])
    assert 0 < C < 1 and 0 <= V < 1
    r = _compute_r_logic(1.0, C, V, beta=0.5, lam=0.3)
    assert r > 0
    # Edge: empty
    C0, V0 = _compute_consistency_scores([])
    assert C0 == 0.0 and V0 == 0.0
    # Edge: single score
    C1, V1 = _compute_consistency_scores([0.8])
    assert C1 == 0.8 and V1 == 0.0
    # LCRO property: higher C → higher r_logic (beta > 0)
    r_high = _compute_r_logic(1.0, 0.9, 0.0, beta=0.5, lam=0.3)
    r_low  = _compute_r_logic(1.0, 0.3, 0.0, beta=0.5, lam=0.3)
    assert r_high > r_low
check("scorer_rewards", test_scorer_rewards)

# 10
def test_eval_metrics():
    # Inline definitions (same as evaluator.py) to avoid heavy import
    def contradiction_rate(v):
        T = len(v)
        if T < 2: return 0.0
        return sum(max(0.0, v[i-1]-v[i]) for i in range(1,T)) / T

    def uncertainty(v):
        # paper Eq 10: Var of raw V_phi scores within a trajectory (matches evaluator.py)
        if len(v) < 2: return 0.0
        return float(np.var(v))

    # Perfect consistency: no contradiction
    assert contradiction_rate([0.8, 0.9, 0.95]) == 0.0
    # Perfect contradiction
    cr = contradiction_rate([0.9, 0.5, 0.1])
    assert cr > 0
    # Uniform scores: zero uncertainty (allow floating point epsilon)
    assert uncertainty([0.7, 0.7, 0.7]) < 1e-10
    # Varying scores: nonzero uncertainty
    assert uncertainty([0.9, 0.3, 0.8, 0.2]) > 0

    # Bootstrap CI
    vals = np.array([0.85, 0.87, 0.83, 0.86, 0.84])
    rng  = np.random.RandomState(42)
    means = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(1000)]
    lo, hi = np.percentile(means, 2.5), np.percentile(means, 97.5)
    assert lo < vals.mean() < hi

    # Wilcoxon test
    a = np.array([0.85, 0.87, 0.83, 0.86, 0.84])
    b = np.array([0.80, 0.78, 0.82, 0.79, 0.81])
    _, p = stats.wilcoxon(a, b)
    assert isinstance(p, float) and 0 <= p <= 1
check("eval_metrics", test_eval_metrics)

# Summary
print()
print("=" * 50)
print(f"Results: {len(PASSED)}/{len(PASSED)+len(FAILED)} checks passed")
if FAILED:
    print("FAILURES:")
    for name, err in FAILED:
        print(f"  {name}: {err}")
    sys.exit(1)
else:
    print("All checks PASSED.")
print("=" * 50)
