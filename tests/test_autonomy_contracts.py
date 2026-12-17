import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from research_agent.asset_discovery import document_links, drive_asset
from research_agent.adapter_runner import confusion_scores
from research_agent.data_inspection import inspect_data
from research_agent.dataset_identity import expected_samples, verify_dataset_rows
from research_agent.glue_repair import glue_contract
from research_agent.paper_harness import apply_repair
from research_agent.process_control import run_owned
from research_agent.review_contract import normalize_review
from research_agent.adaptive_workflow import resource_gaps
from research_agent.runtime_protocol import tensor_at, verify_adapter_receipt


def test_author_asset_links_include_issue_uc_drive_and_zip_without_changing_provenance():
    sources={'README.md':'See https://github.com/a/b/releases/download/v1/model.zip',
             '@issues/2.md':'Author later retraining: https://drive.google.com/uc?export=download&id=author-file_42'}
    links=document_links(sources)
    assert len(links)==2 and any(origin=='@issues/2.md' for origin,url in links)
    asset=drive_asset(next(url for origin,url in links if origin=='@issues/2.md'))
    assert asset['drive_file_id']=='author-file_42' and asset['source_link'].endswith('id=author-file_42')
    assert drive_asset('https://example.com/uc?id=not-author') is None
    assert drive_asset('https://drive.google.com/file/d/author-file_42/view')['url']==asset['url']


def test_glue_fix_is_executable_but_core_constructor_and_shell_are_protected(tmp_path):
    project=tmp_path/'projects/demo';project.mkdir(parents=True)
    core='class Core:\n    def __call__(self,value): return value\n'
    wrapper='from .core import Core\nclass Adapter:\n    def __init__(self): self.network=Core()\n    def forward(self,x): return self.network(x)\n'
    files={'core.py':core,'adapter.py':wrapper}
    for name,text in files.items():(project/name).write_text(text,encoding='utf-8')
    candidate={'directory':'projects/demo','files':list(files),'verified_author_files':{'core.py':'pinned'},'repair_contract':glue_contract(files,{'core.py'})}
    changed=wrapper.replace('self.network(x)','self.network(float(x))')
    updated=apply_repair(tmp_path,candidate,{'reason':'Preserve source numeric dtype','changes':{'adapter.py':changed}},tmp_path)
    assert updated['source_hashes']['core.py']==hashlib.sha256((project/'core.py').read_bytes()).hexdigest()
    assert 'float(x)' in (project/'adapter.py').read_text()
    for filename,text in [('core.py',core+'CHANGED=True\n'),('adapter.py',changed.replace('Core()','Core(7)')),
                          ('adapter.py','import subprocess\n'+changed)]:
        with pytest.raises(ValueError):apply_repair(tmp_path,updated,{'reason':'Unsupported change','changes':{filename:text}},tmp_path)
    assert (project/'core.py').read_text()==core


def test_review_routes_runtime_questions_to_execution_and_preserves_issue_ids():
    old={'issues':[{'id':'stable','category':'runtime_check','description':'Need full test'}]}
    result=normalize_review({'decision':'repair','issues':[{'id':'new','category':'runtime_check','description':'Need full test'}]},old)
    assert result['decision']=='validate' and result['issues'][0]['id']=='stable'
    assert normalize_review({'decision':'validate','issues':[{'category':'source_mismatch','description':'Wrong bound class'}]})['decision']=='repair'
    with pytest.raises(ValueError):normalize_review({'issues':[{'category':'anything','description':'Unclassified'}]})
    assert normalize_review({'decision':'repair','findings':['Legacy review']})['decision']=='repair'


def test_new_dataset_requires_real_resources_not_a_predeclared_native_class(tmp_path):
    plan={'execution_contract':{'dataset':'New-CD','input_modalities':['rgb','nir'],'auxiliary_inputs':['mask_A','mask_B'],'validation_goal':'engineering'}}
    settings={'dataset':{'name':'New-CD','test_pairs':3},'env':{'OPENCD_DATA_ROOT':str(tmp_path)}}
    assert resource_gaps(plan,settings)==[]
    settings['dataset']['name']='LEVIR-CD'
    assert resource_gaps(plan,settings)[0]['type']=='dataset_resource_required'
    with pytest.raises(ValueError):inspect_data(tmp_path,'../')
    (tmp_path/'lists').mkdir();(tmp_path/'lists/test.txt').write_text('first.png\nsecond.png',encoding='utf-8')
    assert inspect_data(tmp_path,'lists/test.txt')['text']=='first.png\nsecond.png'


def test_full_split_identity_rejects_duplicates_wrong_split_and_manifest_omissions(tmp_path):
    class RealRows:
        def __init__(self,paths):self.paths=paths
        def __len__(self):return len(self.paths)
        def get_data_info(self,i):return {'img_path':[str(self.paths[i])]}
    sources={'data.py':'split paths follow the declared dataset source'}
    specs={};datasets={}
    for split in ('train','val','test'):
        directory=tmp_path/split;directory.mkdir()
        paths=[directory/(split+str(i)+'.png') for i in range(2)]
        for path in paths:path.write_bytes(b'image identity fixture')
        datasets[split]=RealRows(paths)
        specs[split]={'sample_root':split,'evidence':{'path':'data.py','quote':sources['data.py']}}
    assert verify_dataset_rows(tmp_path,datasets,specs,sources)['test']['samples']==2
    datasets['test']=RealRows([tmp_path/'test/test0.png']*2)
    with pytest.raises(ValueError,match='Duplicate'):verify_dataset_rows(tmp_path,datasets,specs,sources)
    datasets['test']=RealRows([tmp_path/'train/train0.png',tmp_path/'train/train1.png'])
    with pytest.raises(ValueError,match='out-of-split'):verify_dataset_rows(tmp_path,datasets,specs,sources)


def test_multiclass_and_dictionary_metrics_use_confusion_counts_not_reported_means():
    assert tensor_at({'semantic':[2,{'change':3}]},['semantic',1,'change'])==3
    scores=confusion_scores([[3,1,0],[0,2,1],[1,0,4]])
    assert scores['valid_pixels']==12 and scores['classes'][1]['tp']==2
    assert scores['classes'][1]['f1']==pytest.approx(2/3)
    with pytest.raises(ValueError):confusion_scores([[0,0],[0,0]])
    receipt=dict(version=1,passed=True,execution_contract={'version':1},source_hashes={'x':'a'},inputs_sha256='input',
                 verifier_sha256='tool',scope='adapter_interface_only_not_acceptance',dataset_counts={'train':2,'val':1,'test':1})
    assert verify_adapter_receipt(receipt,{'version':1},{'x':'a'},'input','tool')
    assert not verify_adapter_receipt(receipt,{'version':1},{'x':'changed'},'input','tool')


def test_timeout_terminates_owned_worker_before_it_can_write_late_result(tmp_path):
    marker=tmp_path/'late.txt'
    child="import time,pathlib; time.sleep(1); pathlib.Path("+repr(str(marker))+").write_text('unexpected')"
    with pytest.raises(subprocess.TimeoutExpired):
        run_owned([sys.executable,'-c',child],timeout=.15,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(1.05)
    assert not marker.exists()


def test_timeout_owns_descendant_workers(tmp_path):
    marker=tmp_path/'descendant.txt'
    worker="import time,pathlib; time.sleep(2); pathlib.Path("+repr(str(marker))+").write_text('unexpected')"
    parent="import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',"+repr(worker)+"]); time.sleep(5)"
    with pytest.raises(subprocess.TimeoutExpired):
        run_owned([sys.executable,'-c',parent],timeout=.5,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(2.1)
    assert not marker.exists()
