from research_agent.experience import hooks


def test_unidentified_runtime_accepts_source_guidance_without_claiming_cuda(tmp_path):
    from research_agent.experience.store import ExperienceStore
    store = ExperienceStore(tmp_path)
    query = hooks.stage_environment({'runtime': 'unidentified'}, 'validation')
    assert query == {'runtime': 'unidentified', 'execution_scope': 'unidentified'}
    assert store._env_matches({'execution_scope': 'source_only'}, query)
    assert not store._env_matches({'execution_scope': 'cuda'}, query)
    assert not store._env_matches({'execution_scope': 'cpu'}, query)
    assert hooks.stage_environment({'execution_scope': 'cuda'}, 'validation')['execution_scope'] == 'cuda'
    assert hooks.stage_environment({}, 'candidate')['execution_scope'] == 'source_only'
