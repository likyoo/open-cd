"""Bounded owned subprocesses; a timeout also terminates descendant workers."""

import os
import signal
import subprocess


def windows_job(process):
    """Keep descendants owned even when taskkill is unavailable or restricted."""
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes as w
    class Basic(ctypes.Structure):
        _fields_=[('process_time',ctypes.c_int64),('job_time',ctypes.c_int64),('flags',w.DWORD),
                  ('minimum',ctypes.c_size_t),('maximum',ctypes.c_size_t),('active',w.DWORD),
                  ('affinity',ctypes.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
    class IO(ctypes.Structure):
        _fields_=[(name,ctypes.c_uint64) for name in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
    class Extended(ctypes.Structure):
        _fields_=[('basic',Basic),('io',IO),('process_memory',ctypes.c_size_t),('job_memory',ctypes.c_size_t),
                  ('peak_process',ctypes.c_size_t),('peak_job',ctypes.c_size_t)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateJobObjectW.argtypes=[ctypes.c_void_p,w.LPCWSTR];kernel.CreateJobObjectW.restype=w.HANDLE
    kernel.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]
    kernel.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    kernel.CloseHandle.argtypes=[w.HANDLE]
    handle=kernel.CreateJobObjectW(None,None)
    info=Extended();info.basic.flags=0x2000
    if handle and kernel.SetInformationJobObject(handle,9,ctypes.byref(info),ctypes.sizeof(info)) and kernel.AssignProcessToJobObject(handle,w.HANDLE(int(process._handle))):
        return kernel,handle
    if handle:kernel.CloseHandle(handle)
    return None


def run_owned(command: list[str], *, timeout: float, **kwargs):
    if timeout <= 0:
        raise ValueError('Positive process timeout required')
    options = {'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
    with subprocess.Popen(command, **kwargs, **options) as process:
        job=windows_job(process)
        try:
            returncode=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name=='nt':
                if job:
                    job[0].CloseHandle(job[1]);job=None
                else:
                    try:
                        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=.25)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if process.poll() is None:
                    process.kill()
            else:
                os.killpg(process.pid,signal.SIGKILL)
            process.wait(timeout=5)
            raise
        finally:
            if job:job[0].CloseHandle(job[1])
    return subprocess.CompletedProcess(command,returncode)
