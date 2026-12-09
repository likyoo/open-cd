"""Offline tests of collection rules; never start model execution."""
import hashlib
import json
from pathlib import Path
import tempfile

from research_agent.paper_experiment import collection_fields
from research_agent.paper_training import validate_training_spec, check_training_receipt


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid evidence accepted')


def test_model_needs_both_gates_and_selection_has_own_gate():
    base={'method_type':'model_or_module','engineering_validation':'passed',
          'author_checkpoint_equivalence':'passed','author_checkpoint_report':'reference.json'}
    assert collection_fields(base)['status']=='awaiting_training_validation'
    complete=base|{'training_function_validation':'passed','training_function_report':'train.json','training_function_report_sha256':'hash'}
    assert collection_fields(complete)['collection_review_ready']
    assert not collection_fields(complete|{'training_function_validation':'failed'})['collection_review_ready']
    assert not collection_fields(complete|{'author_checkpoint_equivalence':'failed'})['collection_review_ready']
    assert collection_fields(complete|{'author_checkpoint_equivalence':'unverified'})['status']=='awaiting_author_weight_validation'
    assert collection_fields({'method_type':'training_data_selection','engineering_validation':'passed'})['collection_review_ready']
    assert not collection_fields({'method_type':'training_data_selection'})['collection_review_ready']


def test_training_source_and_receipt_binding():
    quote='criterion = nn.CrossEntropyLoss()'
    spec={'kind':'cross_entropy','output_indices':[-1],'evidence':{'path':'train.py','quote':quote}}
    validate_training_spec(spec,{'train.py':quote})
    rejects(lambda:validate_training_spec(spec,{'train.py':'different'}))
    rejects(lambda:validate_training_spec(spec|{'kind':'unsupported'},{}))
    rejects(lambda:validate_training_spec(spec|{'output_indices':[]},{'train.py':quote}))
    with tempfile.TemporaryDirectory() as folder:
        run=Path(folder);path=run/'training.json';sources={'model.py':'sha'}
        counts={'train':7120,'val':1024,'test':2048}
        evidence={'passed':True,'initialization':'official_checkpoint','candidate_source_hashes':sources,
                  'updates':128,'manifest_sha256':'manifest','dataset_counts':counts,
                  'checks':['author_loss_gradient_update_parity','full_dataset_configuration','native_train_validate',
                            'optimizer_resume_64_to_128','changed_checkpoint_weights','new_process_full_test'],
                  'actions':[{'action':a,'state':'succeeded','result':v} for a,v in
                             [('check',{'dataset_counts':counts}),('train',{'iteration':64}),('resume',{'iteration':128}),('test',{})]]}
        path.write_text(json.dumps(evidence),encoding='utf-8')
        report={'training_function_report':str(path),'training_function_report_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'official_manifest_sha256':'manifest'}
        check_training_receipt(report,run,sources)
        rejects(lambda:check_training_receipt(report,run,{'model.py':'modified'}))
        rejects(lambda:check_training_receipt(report|{'official_manifest_sha256':'different'},run,sources))
        path.write_text('{}',encoding='utf-8')
        rejects(lambda:check_training_receipt(report,run,sources))


if __name__=='__main__':
    test_model_needs_both_gates_and_selection_has_own_gate()
    test_training_source_and_receipt_binding()
    print('PASS collection gates, source citations, training receipt provenance and tamper rejection; no GPU execution')
