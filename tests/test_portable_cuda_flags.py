from research_agent import author_dependencies as module


def test_only_cuda_flag_literals_change_and_paths_keep_spaces():
    source = "value='--maxrregcount 60'\nf(extra_cflags=['-Xcompiler /O2'],extra_cuda_cflags=['--maxrregcount 60','-Xptxas -O3','-ccbin C:/Program Files/MSVC', '-O3', '-DNAME=hello world'])\n"
    actual = module.relocate_source('model.py', source, {'model.py'})
    assert "value='--maxrregcount 60'" in actual
    assert "extra_cflags=['-Xcompiler /O2']" in actual
    assert "'--maxrregcount=60'" in actual
    assert "'-Xptxas=-O3'" in actual
    assert "'-ccbin=C:/Program Files/MSVC'" in actual
    assert "'-DNAME=hello world'" in actual
    assert module.relocate_source('model.py', source, {'model.py'}, reference=True) == actual


