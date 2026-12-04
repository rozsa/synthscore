import numpy as np
import pandas as pd
import pytest

from synthscore import TableSchema, make_splits, predictive


def test_c2st_detects_shift_and_retains_counts():
    rng=np.random.default_rng(3)
    r=pd.DataFrame({'x':rng.normal(size=200),'cat':['a','b']*100})
    s=r.copy()
    s['x']+=8
    s['cat']='new'
    schema=TableSchema(['x'],['cat'])
    result=predictive.c2st(r,s,schema,learners=('linear','tree'),n_permutations=99,exchangeable=True)
    assert (result.scores.auc>.95).all()
    assert (result.scores.p_holm<=.05).all()
    assert result.regions.real_count.sum()==100
    assert result.regions.synthetic_count.sum()==100
    assert len(result.importance)==4
    with pytest.raises(ValueError,match='exchangeable'):
        predictive.c2st(r,s,schema,n_permutations=9)


def test_utility_class_loss_and_regression():
    rng=np.random.default_rng(0)
    def draw(n):
        x=rng.normal(size=n)
        return pd.DataFrame({'x':x,'y':2*x,'c':np.where(x>0,'p','n')})
    r,s,h=draw(200),draw(200),draw(150)
    s['c']='p'
    s['y']=rng.normal(size=200)
    schema=TableSchema(['x','y'],['c'])
    result=predictive.utility(r,s,h,schema,targets=['y','c'],learners=('linear',))
    y,c=result.scores.iloc[0],result.scores.iloc[1]
    assert y.delta_mae>1 and y.delta_r2<-.5
    assert c.tstr_missing_test_classes==('n',)
    assert c.tstr_fit_status=='constant_class'
    assert c.delta_balanced_accuracy<-.3
    assert len(result.per_row)==600


def test_missing_support_and_independent_preprocessing():
    r=pd.DataFrame({'x':[np.nan]*40,'c':['a']*40,'y':np.arange(40.)})
    s=r.copy()
    s['x']=1.
    s['c']='new'
    h=r.copy()
    h['c']='unseen'
    h['y']=np.nan
    schema=TableSchema(['x','y'],['c'],target='y')
    report=predictive.utility(r,s,h,schema,learners=('linear',))
    assert report.scores.status.iloc[0]=='insufficient_support'
    report=predictive.c2st(r,s,schema,learners=('linear',),importance_repeats=0)
    assert report.scores.auc.iloc[0]>.95


def test_xor_and_unequal_counts_reproducible():
    rng=np.random.default_rng(42)
    def draw(n, flip):
        a,b=rng.integers(0,2,(2,n))
        return pd.DataFrame({'a':a,'b':b,'c':a^b^flip})
    real,synth=draw(200,0),draw(500,1)
    schema=TableSchema(categorical=['a','b','c'],target='c')
    kw=dict(learners=('forest',),n_train=80,n_test=100,seed=2,importance_repeats=1)
    a=predictive.c2st(real,synth,schema,**kw)
    b=predictive.c2st(real,synth,schema,**kw)
    pd.testing.assert_frame_equal(a.scores,b.scores)
    assert a.scores.auc.iloc[0]>.99
    assert a.scores.n_test_per_source.iloc[0]==100
    assert set(a.importance.feature)==set(schema.columns)
    u=predictive.utility(real,synth,draw(100,0),schema,learners=('forest',),all_columns=True,n_train=150)
    assert len(u.scores)==3
    assert (u.scores.delta_balanced_accuracy<-.95).all()
    assert (u.scores.delta_log_loss>1).all()
    assert (u.scores.delta_brier>0.2).all()


def test_rule_raw_decode_and_group_ablation():
    rng=np.random.default_rng(1)
    r=pd.DataFrame({'x':rng.normal(size=200),'y':rng.normal(size=200),'g':rng.choice(['a','b'],200)})
    s=r.copy()
    s['x']+=3
    schema=TableSchema(['x','y'],['g'])
    report=predictive.c2st(
        r,s,schema,learners=('tree','forest'),n_train=80,n_test=80,seed=0,
        importance_repeats=1,ablation_groups={'signal':['x'],'nuisance':['y','g']},
    )
    assert 'rule_raw' in report.regions.columns
    assert report.regions.rule_raw.str.contains(r'\bx\b').any()
    assert not report.regions.rule_raw.str.contains('num__').any()
    groups=report.importance.query("status=='exploratory_group'")
    assert set(groups.feature)=={'signal','nuisance'}
    forest=groups.query("learner=='forest'").set_index('feature').auc_drop
    assert forest['signal']>forest['nuisance']


def test_dependence_guard_refuses_permutations_but_auc_ok():
    rng=np.random.default_rng(0)
    base=pd.DataFrame({'x':rng.normal(size=40),'y':rng.normal(size=40)})
    # Exact within-source duplicates (k=5) → train/test contamination risk.
    r=pd.concat([base]*5, ignore_index=True)
    s=pd.concat([base.assign(x=base.x+0.01)]*5, ignore_index=True)
    schema=TableSchema(['x','y'])
    with pytest.raises(predictive.C2STDependenceError, match='permutation p-values refused'):
        predictive.c2st(r,s,schema,learners=('linear',),n_train=80,n_test=80,
                        n_permutations=19,exchangeable=True,importance_repeats=0)
    # Soft path keeps AUC and omits p-values.
    soft=predictive.c2st(r,s,schema,learners=('linear',),n_train=80,n_test=80,
                         n_permutations=19,exchangeable=True,importance_repeats=0,
                         on_dependence='auc_only')
    assert 'auc' in soft.scores.columns
    assert 'p_holm' not in soft.scores.columns
    assert soft.metadata['p_values_status']=='refused_dependence_guard'
    # Raw AUC still available without permutations.
    scores=predictive.c2st(r,s,schema,learners=('linear',),n_train=80,n_test=80,
                           importance_repeats=0)
    assert scores.metadata['support_audit']['refuse_permutations'] is True
    # Explicit research override.
    forced=predictive.c2st(r,s,schema,learners=('linear',),n_train=80,n_test=80,
                           n_permutations=19,exchangeable=True,importance_repeats=0,
                           allow_dependent_rows=True)
    assert 'p_holm' in forced.scores.columns
    assert forced.metadata['p_values_status']=='override_allow_dependent_rows'


def test_sparse_categorical_support_warning():
    rng=np.random.default_rng(2)
    n=120
    g=np.array(['A']*110+['B']*8+['rare']*2)
    r=pd.DataFrame({'x':rng.normal(size=n),'g':g})
    s=r.copy()
    s.loc[s.g=='rare','g']='A'
    schema=TableSchema(['x'],['g'])
    report=predictive.c2st(r,s,schema,learners=('linear',),n_train=50,n_test=50,importance_repeats=0)
    warnings=report.metadata['warnings']
    assert any('rare_categorical' in w or 'one_sided_categorical' in w for w in warnings)
    assert 'report_contract' in report.metadata


def test_dependency_profile_single_vs_all_curves():
    """XOR needs both features: multivariate gain > 0 on real
    synth parity flip hurts all-predictor."""
    rng = np.random.default_rng(7)

    def draw(n, flip=0):
        a, b = rng.integers(0, 2, (2, n))
        return pd.DataFrame({"a": a.astype(str), "b": b.astype(str), "c": (a ^ b ^ flip).astype(str)})

    real, synth, hold = draw(400), draw(400, flip=1), draw(200)
    schema = TableSchema(categorical=["a", "b", "c"], target="c")
    plain = predictive.utility(real, synth, hold, schema, learners=("forest",), n_train=120)
    assert plain.profiles.empty and plain.curves.empty

    report = predictive.utility(
        real, synth, hold, schema, learners=("forest",), n_train=120,
        dependency_profile=True, n_select=40, seed=3,
    )
    assert report.metadata["dependency_profile"] is True
    prof = report.profiles.set_index("learner").loc["forest"]
    assert prof.cardinality == 2
    assert prof.best_single_feature in {"a", "b"}
    assert prof.trtr_gain > 0.3  # all ≫ best single on XOR
    assert prof.trtr_all > prof.trtr_single
    assert prof.delta_all < -0.5  # TSTR fails when parity is flipped
    curves = report.curves
    assert set(curves.budget) == {"unconditional", "single", "all"}
    assert curves.query("source=='trtr' and budget=='all'").primary.iloc[0] == pytest.approx(prof.trtr_all)
    # Selection never uses the evaluation test: select_score is on real holdout only.
    assert prof.n_select == 40 and np.isfinite(prof.select_score)


def test_dependency_profile_regression_and_insufficient_select():
    rng = np.random.default_rng(1)
    x = rng.normal(size=80)
    z = rng.normal(size=80)
    real = pd.DataFrame({"x": x, "z": z, "y": 2 * x + 0.1 * z})
    synth = real.assign(y=rng.normal(size=80))
    hold = pd.DataFrame({"x": rng.normal(size=40), "z": rng.normal(size=40)})
    hold["y"] = 2 * hold.x + 0.1 * hold.z
    schema = TableSchema(["x", "z", "y"], target="y")
    report = predictive.utility(
        real, synth, hold, schema, learners=("linear",), n_train=40,
        dependency_profile=True, n_select=20, seed=0,
    )
    prof = report.profiles.iloc[0]
    assert prof.primary_metric == "r2"
    assert prof.best_single_feature == "x"
    assert prof.profile_source == "real_train"
    assert prof.trtr_all >= prof.trtr_single - 1e-9
    assert prof.delta_all < 0
    tiny = predictive.utility(
        real.iloc[:30], synth.iloc[:30], hold, schema, learners=("linear",),
        n_train=20, dependency_profile=True, n_select=20, seed=0,
    )
    # Select support missing → profiles fail, but legacy scores still run.
    assert tiny.profiles.status.iloc[0] == "insufficient_select_support"
    assert tiny.scores.status.iloc[0] == "ok"
    assert np.isfinite(tiny.scores.trtr_r2.iloc[0])
    assert tiny.curves.empty
    plain = predictive.utility(real, synth, hold, schema, learners=("linear",), n_train=40)
    assert list(plain.profiles.columns)  # schema-stable empty frame
    assert plain.profiles.empty


def test_dependency_profile_empty_target_and_tie_break_and_cap():
    # Empty observed real target must not crash reference fields.
    real = pd.DataFrame({"x": [1.0, 2.0], "c": [pd.NA, pd.NA]})
    synth = pd.DataFrame({"x": [1.0, 2.0], "c": ["a", "b"]})
    hold = pd.DataFrame({"x": [1.0, 2.0, 3.0] * 4, "c": ["a", "b"] * 6})
    schema = TableSchema(["x"], ["c"], target="c")
    report = predictive.utility(
        real, synth, hold, schema, learners=("linear",), dependency_profile=True,
    )
    assert report.scores.status.iloc[0] == "insufficient_support"
    assert report.profiles.status.iloc[0] == "insufficient_support"

    # Equal single-predictor scores → lexicographically first feature name.
    rng = np.random.default_rng(0)
    n = 200
    noise = rng.normal(size=n)
    real = pd.DataFrame({
        "b": noise, "a": noise.copy(), "y": noise + rng.normal(scale=0.01, size=n),
    })
    synth = real.copy()
    hold = real.iloc[:60].copy()
    schema = TableSchema(["a", "b", "y"], target="y")
    tied = predictive.utility(
        real, synth, hold, schema, learners=("linear",), n_train=80,
        dependency_profile=True, n_select=30, seed=1,
    )
    assert tied.profiles.best_single_feature.iloc[0] == "a"
    capped = predictive.utility(
        real, synth, hold, schema, learners=("linear",), n_train=80,
        dependency_profile=True, n_select=30, max_singles=1, seed=1,
    )
    assert capped.profiles.singles_considered.iloc[0] == 1
    assert capped.profiles.best_single_feature.iloc[0] == "a"


def test_summarize_dependency_profiles_hybrid():
    """Task strata from trtr_gain
    optional caller bins
    worst list per learner."""
    rng = np.random.default_rng(11)

    def xor(n, flip=0):
        a, b = rng.integers(0, 2, (2, n))
        return pd.DataFrame({"a": a.astype(str), "b": b.astype(str), "c": (a ^ b ^ flip).astype(str)})

    def simple(n, flip=False):
        x = rng.integers(0, 2, n)
        y = x.copy()
        if flip:
            y = 1 - y
        return pd.DataFrame({"x": x.astype(str), "y": y.astype(str), "z": rng.integers(0, 2, n).astype(str)})

    real = pd.concat([xor(300).add_suffix("_xor"), simple(300).add_suffix("_simple")], axis=1)
    synth = pd.concat([xor(300, 1).add_suffix("_xor"), simple(300, True).add_suffix("_simple")], axis=1)
    hold = pd.concat([xor(120).add_suffix("_xor"), simple(120).add_suffix("_simple")], axis=1)
    schema = TableSchema(categorical=list(real.columns))
    report = predictive.utility(
        real, synth, hold, schema,
        targets=["c_xor", "y_simple"], learners=("forest", "linear"),
        n_train=100, dependency_profile=True, n_select=30, seed=2,
    )
    summary = predictive.summarize_dependency_profiles(
        report,
        one_enough=0.05,
        needs_several=0.2,
        stratum_fn=lambda p: pd.Series(
            np.where(p.cardinality.to_numpy() <= 2, "card<=2", "card>2"), index=p.index,
        ),
        worst_k=2,
        complete_grid=True,
    )
    assert summary.metadata["thresholds_source"] == "caller"
    assert set(summary.labeled.dependency_class) <= {"one_enough", "partial", "needs_several", "undefined"}
    assert "stratum" in summary.labeled.columns
    assert summary.groups.n_targets.sum() == summary.metadata["n_ok"] == 4
    # Zero-count cells appear when complete_grid=True.
    assert (summary.groups.n_targets == 0).any()
    # Worst is per learner (2 learners x up to worst_k).
    assert summary.metadata["n_learners_in_worst"] == 2
    assert set(summary.worst.learner) == {"forest", "linear"}
    assert summary.worst.groupby("learner").size().eq(2).all()
    for _, part in summary.worst.groupby("learner"):
        assert part.delta_all.is_monotonic_increasing
    assert "no default cardinality bins" in summary.metadata["contract"]
    assert "illustrative" in summary.metadata["contract"]

    # Misaligned stratum_fn index must error.
    with pytest.raises(ValueError, match="index-aligned"):
        predictive.summarize_dependency_profiles(
            report, one_enough=0.05, needs_several=0.2,
            stratum_fn=lambda p: pd.Series(["x"] * len(p), index=p.index.astype(str) + "_other"),
        )

    empty = predictive.summarize_dependency_profiles(report.profiles.iloc[:0])
    assert list(empty.labeled.columns)
    assert empty.metadata["n_ok"] == 0


def test_dependence_guard_refuses_cross_table_copies():
    rng = np.random.default_rng(77)
    real = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    synthetic = real.sample(frac=1, random_state=1).reset_index(drop=True)
    schema = TableSchema(numerical=list(real.columns))
    options = dict(learners=("linear",), n_permutations=19, exchangeable=True, importance_repeats=0)
    with pytest.raises(predictive.C2STDependenceError, match="cross_table_exact_overlap_rate"):
        predictive.c2st(real, synthetic, schema, **options)

    report = predictive.c2st(real, synthetic, schema, on_dependence="auc_only", **options)
    audit = report.metadata["support_audit"]
    assert audit["cross_table_exact_overlap_rate"] == 1
    assert audit["within_source_exact_dup_rate"] == 0
    assert report.metadata["p_values_status"] == "refused_dependence_guard"
    assert "auc" in report.scores
    assert "p_value" not in report.scores


def test_dependency_profile_reserves_selection_rows_by_default():
    rng = np.random.default_rng(31)

    def draw(n):
        x, z = rng.normal(size=(2, n))
        return pd.DataFrame({"x": x, "z": z, "y": x + 0.1 * z})

    report = predictive.utility(
        draw(150), draw(150), draw(40), TableSchema(["x", "z", "y"], target="y"),
        learners=("linear",), dependency_profile=True,
    )
    profile = report.profiles.iloc[0]
    assert profile.status == "ok"
    assert profile.best_single_feature == "x"
    assert profile.n_train == 120
    assert profile.n_select == 30
    assert report.scores.n_train.iloc[0] == 120


def test_paired_c2st_reuses_input_split_for_shuffled_reconstructions(monkeypatch):
    from synthscore.metrics import _predictive_c2st

    rng = np.random.default_rng(82)
    real = pd.DataFrame({"x": rng.normal(size=100)}, index=np.arange(100) + 500)
    reconstructed = (real + 10).sample(frac=1, random_state=1)
    schema = TableSchema(numerical=["x"])
    original_audit = _predictive_c2st.audit_c2st_support

    def verify_alignment(real_block, synth_block, schema, **options):
        np.testing.assert_allclose(synth_block.x, real_block.x + 10)
        n_train = options["n_train"]
        assert set(real_block.x.iloc[:n_train]).isdisjoint(real_block.x.iloc[n_train:])
        return original_audit(real_block, synth_block, schema, **options)

    monkeypatch.setattr(_predictive_c2st, "audit_c2st_support", verify_alignment)
    result = predictive.c2st(real, reconstructed, schema, learners=("linear",), paired=True)
    assert result.metadata["paired"] is True
    assert result.scores.auc.iloc[0] == 1
    with pytest.raises(ValueError, match="unique input labels"):
        predictive.c2st(real, reconstructed.reset_index(drop=True), schema, paired=True)
    with pytest.raises(ValueError, match="pooled label permutations"):
        predictive.c2st(real, reconstructed, schema, paired=True, n_permutations=19, exchangeable=True)


def test_c2st_splits_surface_fold_warnings_at_top_level():
    rng = np.random.default_rng(11)
    real = pd.DataFrame(rng.normal(size=(60, 2)), columns=list("ab"))
    synthetic = real.copy()
    schema = TableSchema(numerical=list(real.columns))
    splits = make_splits(len(real), folds=2, repeats=1)
    report = predictive.c2st(
        real, synthetic, schema, learners=("linear",), splits=splits, importance_repeats=0,
    )
    assert "warnings" in report.metadata
    assert any("cross_table_exact_overlap_rate" in warning for warning in report.metadata["warnings"])
    assert report.metadata["fold_metadata"]
