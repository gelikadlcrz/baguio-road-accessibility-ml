"""Integration checks for checkpointing and output publication."""
import json
import sqlite3

import pandas as pd
import pytest

from src.disruption_metrics import DisruptionSimulator
from src.road_disruption_simulation import run, validate_result, sha256
from test_disruption_metrics import case


def test_resume_and_publish(case, tmp_path, monkeypatch):
    sim = DisruptionSimulator(*case)
    meta = {'test': 'same inputs'}
    first = run(sim, meta, tmp_path, limit=2, progress_every=1)
    assert first == {'status':'partial','scenario_count':2}
    assert not (tmp_path/'simulation_summary.json').exists()
    assert not (tmp_path/'segment_accessibility_loss.csv').exists()
    dbpath = tmp_path/'simulation_checkpoint.sqlite3'
    with sqlite3.connect(dbpath) as db:
        old = dict(db.execute('SELECT segment_id, summary FROM scenarios'))
    real = sim.evaluate
    def only_new(sid):
        assert sid not in old, 'A completed scenario was evaluated again.'
        return real(sid)
    monkeypatch.setattr(sim,'evaluate',only_new)
    stats = run(sim,meta,tmp_path,progress_every=1)
    assert stats['status']=='complete'
    assert stats['scenario_count']==len(sim.candidate_ids)
    assert stats['barangay_row_count']==len(sim.candidate_ids)*len(sim.areas)
    with sqlite3.connect(dbpath) as db:
        current = dict(db.execute('SELECT segment_id, summary FROM scenarios'))
    assert all(current[k]==v for k,v in old.items())
    segments = pd.read_csv(tmp_path/'segment_accessibility_loss.csv')
    areas = pd.read_csv(tmp_path/'barangay_accessibility_loss.csv')
    assert segments.physical_segment_id.tolist()==list(sim.candidate_ids)
    assert not areas.duplicated(['physical_segment_id','barangay']).any()
    # Undefined loss is missing, not zero, for an initially unreachable barangay.
    assert areas.loc[areas.barangay=='C','accessibility_loss'].isna().all()
    for name,digest in stats['output_sha256'].items():
        assert sha256(tmp_path/name)==digest
    assert json.loads((tmp_path/'simulation_summary.json').read_text())==stats


def test_changed_metadata_is_rejected(case,tmp_path):
    sim = DisruptionSimulator(*case)
    run(sim,{'version':1},tmp_path,limit=1)
    with pytest.raises(ValueError,match='mismatch'):
        run(sim,{'version':2},tmp_path)


def test_invalid_scenario_is_not_committed(case,tmp_path,monkeypatch):
    sim = DisruptionSimulator(*case)
    real = sim.evaluate
    def broken(sid):
        result = real(sid)
        result.barangay_results = result.barangay_results.iloc[:-1]
        return result
    monkeypatch.setattr(sim,'evaluate',broken)
    with pytest.raises(ValueError,match='coverage'):
        run(sim,{},tmp_path)
    with sqlite3.connect(tmp_path/'simulation_checkpoint.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM scenarios').fetchone()[0]==0
    assert not (tmp_path/'simulation_summary.json').exists()


def test_reject_invalid_aggregation(case):
    sim = DisruptionSimulator(*case)
    result=sim.evaluate('s')
    result.segment_summary['accessibility_loss']=0.99
    with pytest.raises(ValueError,match='barangay mean'):
        validate_result(sim,'s',result.segment_summary,result.barangay_results)


def test_interruption_and_resume(case,tmp_path,monkeypatch):
    sim = DisruptionSimulator(*case)
    real = sim.evaluate
    def interrupt(sid):
        if sid == sim.candidate_ids[1]:
            raise KeyboardInterrupt()
        return real(sid)
    monkeypatch.setattr(sim,'evaluate',interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(sim,{},tmp_path)
    with sqlite3.connect(tmp_path/'simulation_checkpoint.sqlite3') as db:
        assert db.execute('SELECT COUNT(*) FROM scenarios').fetchone()[0]==1
    monkeypatch.setattr(sim,'evaluate',real)
    assert run(sim,{},tmp_path)['status']=='complete'
