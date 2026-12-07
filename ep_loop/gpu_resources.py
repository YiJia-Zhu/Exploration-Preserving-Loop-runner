"""Read-only GPU admission checks and training memory snapshots."""
from contextlib import contextmanager
import csv
import io
from pathlib import Path
import subprocess
import threading


def gpu_status(*, timeout=None):
    def query(fields, kind):
        raw = subprocess.check_output(
            ['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'],
            text=True, timeout=timeout,
        )
        rows = csv.reader(io.StringIO(raw), skipinitialspace=True)
        return (tuple(field.strip() for field in row) for row in rows if row)

    devices = {}
    for index, uuid, total, used, free in query('index,uuid,memory.total,memory.used,memory.free', 'gpu'):
        devices[uuid] = dict(index=index, uuid=uuid, memory_total_MiB=int(total),
                             memory_used_MiB=int(used), memory_free_MiB=int(free), processes=[])
    for uuid, pid, name, used in query('gpu_uuid,pid,process_name,used_memory', 'compute-apps'):
        if uuid not in devices:
            continue
        pid = int(pid)
        parent_pid = process_group_id = None
        try:
            # The process name in /proc stat can itself contain spaces and parentheses.
            stat = Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()
            parent_pid, process_group_id = map(int, stat[1:3])
        except (OSError, ValueError):
            pass  # Short-lived processes can exit between the two reads.
        devices[uuid]['processes'].append(dict(pid=pid, name=name,
            memory_used_MiB=int(used) if used.isdecimal() else None,
            parent_pid=parent_pid, process_group_id=process_group_id))
    return sorted(devices.values(), key=lambda row: int(row['index']))


def record_gpu_memory(observer, update, phase, point, *, device=None, **fields):
    try:
        fields['gpus'] = gpu_status(timeout=3)
        if device is not None:
            import torch
            fields.update(pytorch_allocated_bytes=torch.cuda.memory_allocated(device),
                          pytorch_reserved_bytes=torch.cuda.memory_reserved(device))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        fields.update(error_type=type(exc).__name__, error=str(exc))
    observer.event('gpu_memory', update=update, phase=phase, point=point, **fields)


@contextmanager
def watch_gpu_memory(observer, update, phase, *, device):
    record_gpu_memory(observer, update, phase, 'before', device=device)
    stop = threading.Event()

    def poll():
        while not stop.wait(1):
            record_gpu_memory(observer, update, phase, 'during')

    sampler = threading.Thread(target=poll, name='ep-loop-gpu-memory', daemon=True)
    sampler.start()
    status = 'failed'
    try:
        yield
        status = 'completed'
    finally:
        stop.set()
        sampler.join()
        record_gpu_memory(observer, update, phase, 'after', device=device, status=status)


def require_idle_gpus(indices):
    wanted={str(x) for x in indices}
    devices={row['index']:row for row in gpu_status()}
    if wanted-set(devices):raise ValueError(f'Unknown GPU IDs: {sorted(wanted-set(devices))}')
    busy=[devices[i] for i in sorted(wanted)
          if devices[i]['processes'] or devices[i]['memory_used_MiB']>64]
    if busy:raise RuntimeError(f'GPUs are occupied or reserved; no inference/training started: {busy}')
    return [devices[str(i)] for i in indices]
