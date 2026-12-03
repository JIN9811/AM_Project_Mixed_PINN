"""Integration check: actual optimization, early stop, restore, final test, resume."""
from pathlib import Path
from types import SimpleNamespace
import json
import time
import torch
import experiment as ex
import train


def main():
    original=ex.read_config
    c=original()
    # Force a plateau decision in a short real run: almost 100% improvement is
    # deliberately unattainable. This policy is only used for this integration test.
    c['early_stopping'].update(adam_min_steps=5,adam_patience_evaluations=1,relative_min_delta=.999999)
    ex.read_config=lambda:c.copy()
    out=ex.ROOT/f'runs/validation_workflow_{int(time.time())}'
    args=SimpleNamespace(device='cuda',variant='full',seed=0,adam_steps=20,lbfgs_steps=4,
                         checkpoint_every=5,output=str(out),resume=False)
    train.train(args)
    status=json.loads((out/'status.json').read_text(encoding='utf-8'))
    assert status['adam_actual_steps']==10,status
    assert status['adam_stop_reason']=='validation_patience',status
    selected=torch.load(out/'best_validation.pt',map_location='cpu',weights_only=False)
    final=torch.load(out/'model_final.pt',map_location='cpu',weights_only=False)
    for k in final['model']:
        torch.testing.assert_close(final['model'][k],selected['model'][k],rtol=0,atol=0)
    a=__import__('numpy').load(out/'evaluation/centroids_test_predictions.npz')
    assert len(a['xy'])==2000
    args.resume=True
    train.train(args)
    resumed=json.loads((out/'status.json').read_text(encoding='utf-8'))
    assert resumed['status']=='completed'
    ex.save_json(ex.ROOT/'validation_workflow.json',dict(passed=True,run=str(out),checks=[
        'Actual CUDA Adam ends at 10/20 under forced validation plateau',
        'Final selected weights equal best validation checkpoint exactly',
        'Final test has 2000 held-out centroids',
        'Completed L-BFGS checkpoint resumes and evaluates successfully']))
    print('ALL WORKFLOW CHECKS PASSED')


if __name__=='__main__':
    main()
