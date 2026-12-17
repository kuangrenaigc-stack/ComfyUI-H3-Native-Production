"""Recover only verified publication after successful descendant cleanup."""
import hashlib
import json
from pathlib import Path

def published_after_cleanup(job,videos):
    try:
        supervisor=json.loads((job/'supervisor-result.json').read_text())
        if supervisor.get('cleanup_complete') is not True or supervisor.get('cancelled'):
            return False
        if supervisor.get('worker_returncode')!=0:return False
        result_path=job/('series-result.json' if (job/'series-result.json').exists() else 'stage-result.json')
        result=json.loads(result_path.read_text())
        if result.get('returncode')!=0:return False
        item=result['published_video'];output=Path(videos)/item['filename']
        if output.resolve().parent!=Path(videos).resolve():return False
        digest=hashlib.sha256()
        with output.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4*1024**2),b''):digest.update(chunk)
        if digest.hexdigest()!=item['sha256']:return False
        (job/'delivery-warning.json').write_text(json.dumps(dict(
            reason='Publication succeeded; supervisor cleaned residual descendants',
            published_video=item,cleanup_complete=True),indent=2))
        return True
    except (OSError,ValueError,KeyError,TypeError):return False



def generation_failure(job):
    log = job / 'run.log'
    try:
        with log.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 512 * 1024))
            tail = stream.read().decode(errors='replace')
    except OSError:
        return f'生成失敗，紀錄：{log}'

    # A low-memory retry or a later phase can fail for a different reason.
    marker = 'H3_PASS_START '
    attempt = tail.rsplit(marker, 1)[-1]
    label = ''
    completion = 'H3_PASS_COMPLETE '
    if completion in attempt:
        try:
            result = json.loads(attempt.rsplit(completion, 1)[-1].splitlines()[0])
            if result.get('returncode') == 0:
                return f'生成失敗，紀錄：{log}'
        except (IndexError, ValueError, AttributeError):
            pass
    if marker in tail:
        try:
            phase = json.loads(attempt.splitlines()[0]).get('label', '')
            label = {'draft': '一採', 'final-suffix': '二採'}.get(phase, phase)
        except (IndexError, ValueError, AttributeError):
            pass
    detail = attempt.lower()
    if 'illegal memory access' in detail or 'cudaerrorillegaladdress' in detail:
        reason = 'CUDA 非法記憶體存取'
    elif 'torch.outofmemoryerror' in detail or 'cuda out of memory' in detail or '"cuda_oom": true' in detail:
        reason = 'GPU 顯存不足（OOM）'
    else:
        reason = ''
    prefix = f'{label}生成失敗' if label else '生成失敗'
    if reason:
        prefix += f'（{reason}）'
    return f'{prefix}，紀錄：{log}'
