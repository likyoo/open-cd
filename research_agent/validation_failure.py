"""Classify observed execution failures before requesting model repairs."""


def classify_failure(message: str) -> str:
    text = message.lower()
    if any(value in text for value in ('cuda out of memory', 'torch.outofmemoryerror',
                                       'cublas_status_alloc_failed', 'not enough memory')):
        return 'resource_insufficient'
    if any(value in text for value in ('native build toolchain', 'ninja is required', 'cuda_home environment variable is not set', 'nvcc not found', 'cl.exe failed', 'microsoft visual c++')):
        return 'environment_error'
    if 'bad escape' in text and '_substitute_env_variables' in text:
        return 'environment_error'
    if any(value in text for value in ('modulenotfounderror', 'importerror:', 'dll load failed',
                                       'no kernel image is available', 'cuda driver version is insufficient',
                                       'not compiled with cuda', 'not compiled with gpu support', 'winerror 126')):
        return 'environment_error'
    if any(value in text for value in ('mat1 and mat2 shapes cannot be multiplied',
                                       'must match the size of tensor')):
        return 'model_implementation_error'
    return 'unclassified_execution_error'

