"""Independent, hand-calculated cases for single physical segment closure."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.disruption_metrics import DisruptionSimulator


def road(g, u, v, key, length, sid, eligible=True):
    g.add_edge(u, v, key=key, length=length, edge_kind='road',
               physical_segment_id=sid, closure_candidate=eligible)


@pytest.fixture
def case():
    g = nx.MultiDiGraph()
    g.add_nodes_from(['a', 'b', 'c', 'd', 'h', 'j', 'unreachable', 'x'], phase='P')
    # s closes both directions and both split parts, but not a parallel road.
    road(g, 'a', 'x', 's1', 20, 's')
    road(g, 'x', 'b', 's2', 30, 's')
    road(g, 'b', 'x', 's3', 30, 's')
    road(g, 'x', 'a', 's4', 20, 's')
    road(g, 'a', 'b', 'parallel', 100, 'parallel')
    road(g, 'b', 'h', 'access', 50, 'hospital')
    road(g, 'c', 'h', 'c', 100, 'c')
    road(g, 'd', 'j', 'j', 10, 'other')
    road(g, 'a', 'j', 'long', 300, 'long', False)
    g.add_node('arr', phase='A')
    g.add_edge('h', 'arr', key='transition', length=0,
               edge_kind='policy_transition', closure_candidate=False, physical_segment_id='')
    g.add_node('dep', phase='D')
    g.add_edge('dep', 'h', key='transition', length=0,
               edge_kind='policy_transition', closure_candidate=False, physical_segment_id='')
    b = pd.DataFrame({'barangay': ['A','A','A','B','C'], 'origin_node': ['a','b','c','d','unreachable'],
                      'reachable': [True,True,True,True,False], 'distance_m': [100,50,100,10,np.nan]})
    h = pd.DataFrame({'access_point_id':['H1','H2'], 'hospital':['Hospital','Hospital'], 'hospital_node':['h','j']})
    s = pd.DataFrame({'physical_segment_id':['s','parallel','hospital','c','other','long'],
                      'closure_candidate':[True,True,True,True,True,False]})
    return g,b,h,s


def test_no_closure(case):
    sim = DisruptionSimulator(*case)
    result = sim.evaluate()
    assert result.segment_summary['accessibility_loss'] == 0
    assert result.segment_summary['loss_eligible_barangays'] == 2
    assert result.segment_summary['affected_origins'] == 0
    assert np.isnan(result.barangay_results.set_index('barangay').loc['C','accessibility_loss'])


def test_physical_split_reciprocal_and_parallel(case):
    sim = DisruptionSimulator(*case)
    result = sim.evaluate('s')
    assert result.segment_summary['removed_routing_edges'] == 4
    assert result.origin_results.set_index('origin_node').loc['a','post_distance_m'] == 150
    assert result.segment_summary['detour_origins'] == 1
    assert result.segment_summary['accessibility_loss'] == pytest.approx((0.5/3)/2)
    assert result.segment_summary['origin_weighted_loss'] == pytest.approx(0.5/4)


def test_isolation_and_fixed_denominators(case):
    r = DisruptionSimulator(*case).evaluate('c')
    assert r.segment_summary['newly_isolated_origins'] == 1
    assert r.segment_summary['loss_eligible_origins'] == 4
    assert r.segment_summary['accessibility_loss'] == pytest.approx(1/6)
    assert r.segment_summary['loss_cap_2p0'] == pytest.approx(2/6)
    assert r.segment_summary['loss_cap_0p5'] == pytest.approx(0.5/6)
    assert np.isnan(r.origin_results.set_index('origin_node').loc['unreachable','accessibility_loss'])


def test_alternate_entrance_and_policy_transition(case):
    sim = DisruptionSimulator(*case)
    # Removing one inbound segment does not deactivate h if another survives.
    assert sim.active_hospital_nodes('hospital') == {'h','j'}
    r = sim.evaluate('hospital')
    assert r.origin_results.set_index('origin_node').loc['a','post_distance_m'] == 300
    assert r.segment_summary['newly_isolated_origins'] == 0
    assert r.origin_results.set_index('origin_node').loc['a','accessibility_loss'] == 1
    assert r.origin_results.set_index('origin_node').loc['a','relative_increase'] == 2
    assert r.segment_summary['active_hospitals'] == 1
    # Eliminate other entrance while h remains active.
    g,b,h,s = case
    g.remove_edge('a','j','long')
    sim = DisruptionSimulator(g,b,h,s)
    assert sim.active_hospital_nodes('other') == {'h'}
    r = sim.evaluate('other')
    assert r.segment_summary['inactive_hospital_entrances'] == 1
    assert r.segment_summary['active_hospitals'] == 1
    assert r.segment_summary['newly_isolated_origins'] == 1


def test_all_entrances_closed_and_zero_transition_not_access():
    g = nx.MultiDiGraph()
    g.add_nodes_from(['a','h','dep'], phase='P')
    road(g,'a','h','k',10,'s')
    g.add_edge('dep','h',length=0,edge_kind='policy_transition',closure_candidate=False)
    b=pd.DataFrame({'barangay':['A'],'origin_node':['a'],'reachable':[True],'distance_m':[10]})
    h=pd.DataFrame({'access_point_id':['H'],'hospital':['H'],'hospital_node':['h']})
    s=pd.DataFrame({'physical_segment_id':['s'],'closure_candidate':[True]})
    r=DisruptionSimulator(g,b,h,s).evaluate('s')
    assert r.segment_summary['active_hospital_entrances']==0
    assert r.segment_summary['newly_isolated_origins']==1
    assert r.segment_summary['accessibility_loss']==1
    assert np.isnan(r.segment_summary['mean_added_distance_m'])


def test_zero_baseline_distance(case):
    g,b,h,s=case
    b.loc[len(b)]=['B','j',True,0]
    sim=DisruptionSimulator(g,b,h,s)
    r=sim.evaluate('c')
    assert r.segment_summary['zero_baseline_distance_origins']==1
    assert r.segment_summary['loss_eligible_origins']==4
    assert np.isnan(r.origin_results.set_index('origin_node').loc['j','accessibility_loss'])


def test_independent_scenarios_and_ineligible(case):
    sim=DisruptionSimulator(*case)
    original=set(sim.graph.edges(keys=True))
    first=sim.evaluate('s').origin_results
    sim.evaluate('c')
    pd.testing.assert_frame_equal(first,sim.evaluate('s').origin_results)
    assert set(sim.graph.edges(keys=True))==original
    with pytest.raises(ValueError,match='Not an eligible'):
        sim.evaluate('long')
    with pytest.raises(ValueError,match='Not an eligible'):
        sim.evaluate('missing')


@pytest.mark.parametrize('kind',['distance','reachability','duplicate','missing_node','candidate_flag'])
def test_reject_invalid_inputs(case,kind):
    g,b,h,s=case
    if kind=='distance': b.loc[0,'distance_m']=101
    elif kind=='reachability': b.loc[0,['reachable','distance_m']]=[False,np.nan]
    elif kind=='duplicate': b=pd.concat([b,b.iloc[:1]],ignore_index=True)
    elif kind=='missing_node': b.loc[0,'origin_node']='missing'
    else: s.loc[s.physical_segment_id=='s','closure_candidate']=False
    with pytest.raises(ValueError): DisruptionSimulator(g,b,h,s)


def test_distance_tolerance_and_monotonicity(case,monkeypatch):
    sim=DisruptionSimulator(*case)
    actual=sim.distances()
    tiny=actual.copy(); tiny[0]-=0.0005
    monkeypatch.setattr(sim,'distances',lambda _:tiny)
    assert sim.evaluate('s').segment_summary['accessibility_loss']==0
    tiny[0]-=1
    with pytest.raises(ValueError,match='shortened'): sim.evaluate('s')
    tiny[0]=actual[0]; tiny[-1]=100
    with pytest.raises(ValueError,match='newly reachable'): sim.evaluate('s')


def test_one_way_direction_and_parallel_same_endpoints():
    g=nx.MultiDiGraph();g.add_nodes_from(['a','b','h'],phase='P')
    road(g,'a','b','short',10,'s');road(g,'a','b','long',30,'p');road(g,'b','h','h',10,'h')
    b=pd.DataFrame({'barangay':['A','A'],'origin_node':['a','b'],'reachable':[True,True],'distance_m':[20,10]})
    h=pd.DataFrame({'access_point_id':['H'],'hospital':['H'],'hospital_node':['h']})
    s=pd.DataFrame({'physical_segment_id':['s','p','h'],'closure_candidate':[True]*3})
    sim=DisruptionSimulator(g,b,h,s)
    assert list(sim.distances('s'))==[40,10]
    assert sim.evaluate('p').segment_summary['accessibility_loss']==0
