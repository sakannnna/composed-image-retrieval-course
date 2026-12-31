"""Independently compare saved predictions with the upstream MA-CIR scorer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_pilot import ROOT, dump, extract_functions, rank_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    folder = ROOT/'results'/('smoke' if args.smoke else 'pilot')
    run = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    ours = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    images = torch.load(ROOT/'cache'/run['cache_key']/'features.pt', map_location='cpu', weights_only=True)
    query_features = torch.load(folder/'query_features.pt', map_location='cpu', weights_only=True)['features']
    comparisons = {}
    for method, features in query_features.items():
        rows = json.loads((folder/f'{method}_rankings.json').read_text(encoding='utf-8'))

        def fixed_predictions(*a, **kw):
            return (features, [r['reference_image'] for r in rows], [r['target_image'] for r in rows],
                    [r['composition_type'] for r in rows], [r['condition_type'] for r in rows])

        official = extract_functions(ROOT/'vendor/macir/eval.py', ['macir_compute_test_metrics'],
                                     {'macir_generate_test_predictions': fixed_predictions})
        score = official['macir_compute_test_metrics'](None, None, images['features'], images['names'],
                                                       [], None, 'full', 'phi', 'all')
        deltas = {key: abs(value['recall_at1']-ours[method]['composition_type'][key]['R@1'])
                  for key, value in score.items()}
        assert max(deltas.values()) < 1e-4, (method, deltas)
        assert set(score) == set(ours[method]['composition_type'])
        comparisons[method] = {'official_full_metrics': score, 'max_difference_percentage_points': max(deltas.values())}
    # Small known ranking: the reference must be excluded even if its score is highest.
    q = [{'query_id': 0, 'reference_image':'ref', 'target_image':'target',
          'relative_caption':'example', 'condition_type':'add', 'composition_type':'color'}]
    case = rank_predictions(torch.tensor([[1.0, 0.1, 0.9]]), ['ref','wrong','target'], q)[0]
    assert case['target_rank'] == 1 and case['top100'][0]['image'] == 'target'
    case = rank_predictions(torch.tensor([[1.0, 0.9, 0.1]]), ['ref','wrong','target'], q)[0]
    assert case['target_rank'] == 2
    dump(folder/'scoring_verification.json', {'passed': True, 'known_ranking_checks': 2, 'comparison': comparisons,
         'scope': 'official scorer on identical saved features and query metadata; not an independent model implementation'})
    print('OFFICIAL SCORER MATCH', list(comparisons), flush=True)


if __name__ == '__main__':
    main()
