"""Offline source-study report validation and budget-exit checks."""
from research_agent.source_study import validate_source_report, incomplete_report, usable, source_page


def test_selector_report_and_budget_exit():
    source = 'class Selector: pass'
    plan = {k:f'{k}: source-backed selector adapter with full training pool and matched control.' for k in ('mechanism','adapter','protocol','control')}
    plan.update(open_checks=[], blockers=[], scope_notes=[], decision='implement',reason='Selector integration uses training indices; no model checkpoint required.',evidence=[{'path':'selector.py','quote':source}])
    validate_source_report(plan,{'selector.py':source})
    assert usable(plan)
    for refs in ([{'path':'missing.py','quote':source}],[{'path':'selector.py','quote':'fabricated source snippet'}]):
        try:
            validate_source_report(plan|{'evidence':refs},{'selector.py':source})
        except ValueError as error:
            assert 'evidence[0]' in str(error)
        else:
            raise AssertionError('Invalid citation accepted')
    incomplete=incomplete_report('LimitsExceeded',{'selector.py':source},'author/repo','a'*40)
    assert incomplete['decision']=='needs_evidence' and not usable(incomplete)
    assert incomplete['files_read']==['selector.py'] and incomplete['source_study_exit']=='LimitsExceeded'


def test_paging_reaches_middle_and_end_without_silent_elision():
    text='A'*8000+'def _precompute(): pass\ndef _score_pool(): pass\n'+'Z'*12000
    first=source_page(text,'pruning/selector.py')
    middle=source_page(text,'pruning/selector.py',8000)
    last=source_page(text,'pruning/selector.py',16000)
    assert 'read pruning/selector.py 8000' in first and 'def _precompute' not in first
    assert 'def _precompute' in middle and 'def _score_pool' in middle
    assert 'End of file.' in last
    assert max(map(len,(first,middle,last)))<10000
    try:
        source_page(text,'file.py',len(text)+1)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid offset accepted')


if __name__=='__main__':
    test_selector_report_and_budget_exit()
    test_paging_reaches_middle_and_end_without_silent_elision()
    print('PASS selector source evidence, actionable citation errors and incomplete-study state')
