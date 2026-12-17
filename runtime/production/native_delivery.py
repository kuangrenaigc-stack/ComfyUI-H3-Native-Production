"""Publish unchanged native MP4 files into one flat numbered server folder."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,re,shutil,tempfile
STATE=Path('/opt/h3/state')
VIDEOS=Path('/opt/h3/videos')
DRAFTS=Path('/opt/h3/drafts')
def atomic_json(path,data):
 fd,temp=tempfile.mkstemp(prefix='.index-',dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:
   json.dump(data,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
  os.replace(temp,path);sync_directory(path.parent)
 finally:Path(temp).unlink(missing_ok=True)
def sync_directory(path):
 fd=os.open(path,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def destination(row):
 number=row['number']
 if type(number) is not int or number<1 or row['filename']!=f'影片_{number:04d}.mp4':
  raise ValueError('Invalid publication index entry')
 return VIDEOS/row['filename']
def finish_reservation(row,reserved):
 reservation=next((r for r in reserved if r['final_source']==row['source']),None)
 if reservation:
  if reservation['number']!=row['number']:raise ValueError('Publication reservation number mismatch')
  reservation.update(status='finalized',published_video=row)
  atomic_json(STATE/'draft-reservations.json',reserved)
def recover_publication(rows,reserved):
 pending=STATE/'pending-publication.json'
 if not pending.exists():return rows
 row=json.loads(pending.read_text());dest=destination(row)
 if dest.exists():
  if not dest.is_file() or sha(dest)!=row['sha256']:
   raise ValueError('Interrupted publication destination SHA256 mismatch: '+str(dest))
  existing=next((r for r in rows if r['number']==row['number']),None)
  if existing is not None and existing!=row:raise ValueError('Publication journal conflicts with index')
  if existing is None:
   rows.append(row);atomic_json(STATE/'index.json',rows)
  finish_reservation(row,reserved)
 pending.unlink();sync_directory(STATE)
 return rows
def reservations():
 path=STATE/'draft-reservations.json'
 return json.loads(path.read_text()) if path.exists() else []
def numbers():
 index=STATE/'index.json'
 historical=[row['number'] for row in json.loads(index.read_text())] if index.exists() else []
 return historical+[int(m.group(1)) for p in VIDEOS.iterdir() if (m:=re.fullmatch(r'影片_(\d+)\.mp4',p.name))]
def publish_draft(source,final_source,label):
 source=Path(source).resolve(strict=True);final_source=str(Path(final_source).resolve())
 STATE.mkdir(parents=True,exist_ok=True);VIDEOS.mkdir(exist_ok=True);DRAFTS.mkdir(exist_ok=True)
 digest=sha(source)
 with (STATE/'publish.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  rows=reservations();row=next((r for r in rows if r['final_source']==final_source),None)
  if row:
   if row['sha256']!=digest:raise ValueError('A different draft already owns this job number')
  else:
   number=max(numbers()+[r['number'] for r in rows],default=0)+1
   row=dict(number=number,filename=f'草稿_{number:04d}.mp4',source=str(source),final_source=final_source,
            label=label,sha256=digest,bytes=source.stat().st_size,status='awaiting_user_approval')
   rows.append(row)
  dest=DRAFTS/row['filename']
  if dest.is_symlink():
   if dest.resolve()!=source:raise ValueError('Draft destination points to another job')
  else:archive_mp4(source, dest)
  atomic_json(STATE/'draft-reservations.json',rows)
  return row
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4*1024**2):h.update(b)
 return h.hexdigest()

def archive_mp4(source, destination):
    """Keep a verified, independent copy under a stable, non-overwriting name."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if not source.is_file() or source.suffix.lower() != '.mp4' or not source.stat().st_size:
        raise ValueError(f'Cannot archive incomplete MP4: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = sha(source)
    if destination.exists() or destination.is_symlink():
        if destination.is_file() and sha(destination) == digest:
            return destination
        raise FileExistsError(f'Archive name already has different contents: {destination}')
    fd, temporary = tempfile.mkstemp(prefix='.archiving-', dir=destination.parent)
    os.close(fd)
    try:
        copied = Path(temporary)
        shutil.copyfile(source, copied)
        if sha(copied) != digest:
            raise ValueError(f'Archive copy SHA256 mismatch: {destination}')
        os.chmod(copied, 0o644)
        with copied.open('rb') as stream:
            os.fsync(stream.fileno())
        try:
            os.link(copied, destination)
        except FileExistsError:
            if not destination.is_file() or sha(destination) != digest:
                raise
        sync_directory(destination.parent)
        return destination
    finally:
        Path(temporary).unlink(missing_ok=True)


def archive_job_draft(folder):
    """Store a completed first-pass draft, including its segment when applicable."""
    folder = Path(folder)
    job = folder.parent
    suffix = ''
    if re.fullmatch(r'segment[12]', job.name):
        suffix = f'_第{job.name[-1]}段'
        job = job.parent
    return archive_mp4(folder / 'generated.mp4', DRAFTS / f'草稿_{job.name}{suffix}.mp4')


def publish(source,label,expected=None,preferred=None):
 source=Path(source).resolve(strict=True)
 if not source.is_file() or source.suffix.lower()!='.mp4':raise ValueError('Publication source must be an MP4 file')
 VIDEOS.mkdir(exist_ok=True);STATE.mkdir(parents=True,exist_ok=True)
 with (STATE/'publish.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  index=STATE/'index.json';rows=json.loads(index.read_text()) if index.exists() else []
  reserved=reservations();rows=recover_publication(rows,reserved)
  reservation=next((r for r in reserved if r['final_source']==str(source)),None)
  digest=sha(source)
  if expected and digest!=expected:raise ValueError('Source SHA256 mismatch: '+str(source))
  for row in rows:
   if not row.get('deleted',False) and row['sha256']==digest and (not reservation or row['number']==reservation['number']):
    dest=destination(row)
    if not dest.is_file() or sha(dest)!=digest:raise ValueError('Published destination SHA256 mismatch: '+str(dest))
    finish_reservation(row,reserved)
    return row
  nums=numbers()+[r['number'] for r in reserved]
  if reservation:
   if preferred is not None and preferred!=reservation['number']:raise ValueError('Final number must match approved draft')
   number=reservation['number']
  else:
   if preferred is not None and any(r['number']==preferred for r in reserved):raise ValueError('Number reserved by another draft')
   number=preferred if preferred is not None else max(nums,default=0)+1
  dest=destination(dict(number=number,filename=f'影片_{number:04d}.mp4'))
  if dest.exists() or dest.is_symlink():raise ValueError('Publication destination already exists: '+str(dest))
  fd,temp=tempfile.mkstemp(prefix='.publishing-',dir=VIDEOS);os.close(fd)
  try:
   shutil.copyfile(source,temp)
   if sha(Path(temp))!=digest:raise ValueError('Publication copy SHA256 mismatch')
   os.chmod(temp,0o644)
   with open(temp,'rb') as copied:os.fsync(copied.fileno())
   row=dict(number=number,filename=dest.name,source=str(source),label=label,sha256=digest,bytes=Path(temp).stat().st_size,native_unchanged=True)
   atomic_json(STATE/'pending-publication.json',row)
   os.replace(temp,dest);sync_directory(VIDEOS)
  finally:Path(temp).unlink(missing_ok=True)
  rows.append(row);atomic_json(index,rows)
  finish_reservation(row,reserved)
  (STATE/'pending-publication.json').unlink();sync_directory(STATE)
  return row
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--label',default='');args=p.parse_args()
 print(json.dumps(publish(args.source,args.label),ensure_ascii=False))
