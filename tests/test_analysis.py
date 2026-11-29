import unittest
import numpy as np,pandas as pd
from analyze import parse_lineup,prepare,cross_fit,teammate_edges

def fixture():
 return pd.DataFrame([dict(game_id=f'{i:03}',team='A',opp='B',location_team='home',period=1,stint=1,lineup_team=', '.join(f'{j} Player{j}' for j in range(1,6)),lineup_opp=', '.join(f'{j} Player{j}' for j in range(6,11)),secs_played=60,pts_team=10+i,poss_team=10) for i in range(10)])
class AnalysisTests(unittest.TestCase):
 def test_grain_and_zero_possession_rows(self):
  raw=fixture();raw.loc[0,'poss_team']=0;raw.loc[0,'pts_team']=2
  rows,names,excluded,points=prepare(raw);self.assertEqual((len(rows),excluded,points),(9,1,2))
  with self.assertRaises(ValueError):prepare(pd.concat([fixture(),fixture().iloc[:1]]))
  with self.assertRaises(ValueError):parse_lineup('1 A, 1 A, 2 B, 3 C, 4 D')
 def test_held_game_outcome_does_not_change_its_prediction(self):
  rows,_,_,_=prepare(fixture());before,_=cross_fit(rows,450)
  changed=rows.copy();changed.loc[changed.game_id=='000','pts_team']=10000
  after,_=cross_fit(changed,450)
  self.assertAlmostEqual(before[0],after[0],places=8)
 def test_pairs_use_exposure_not_mean_of_rates(self):
  rows,names,_,_=prepare(fixture());rows['expected_per_100']=100
  edges=teammate_edges(rows,names,1,2,500)
  self.assertEqual(len(edges),10)
  self.assertEqual(edges.iloc[0].possessions,100)
  self.assertAlmostEqual(edges.iloc[0].actual_off_rating,145)
  self.assertAlmostEqual(edges.iloc[0].shrunk_above_expected_per_100,7.5)
  self.assertTrue(np.isfinite(edges.approx_95_low).all())
