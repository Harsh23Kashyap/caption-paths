"""Acquire pinned upstream inputs; never execute upstream Python."""
import hashlib,io,json,tarfile
from pathlib import Path
import requests
from huggingface_hub import hf_hub_download
p=Path(__file__).parent;src=p/'sources';src.mkdir(exist_ok=True)
expected=json.loads((p/'cohort.json').read_text())['dataset_sha256'];pin='c8ddc41cdb0fcdf39f711875c9c72c14bbbbb0dc'
r=requests.get(f'https://raw.githubusercontent.com/TAU-VAILab/hierarcaps/{pin}/data/hierarcaps_test.csv',timeout=90);r.raise_for_status();assert hashlib.sha256(r.content).hexdigest()==expected;(src/'hierarcaps_test.csv').write_bytes(r.content)
meta=json.loads((p/'IMAGE_INPUTS.json').read_text());wanted=meta['images'];dest=src/'images';dest.mkdir(exist_ok=True)
if any(not (dest/name).exists() or hashlib.sha256((dest/name).read_bytes()).hexdigest()!=h for name,h in wanted.items()):
 r=requests.get(meta['source'],timeout=240);r.raise_for_status();found=set()
 with tarfile.open(fileobj=io.BytesIO(r.content),mode='r:gz') as archive:
  for member in archive.getmembers():
   name=Path(member.name).name
   if member.isfile() and name in wanted:
    body=archive.extractfile(member).read();assert hashlib.sha256(body).hexdigest()==wanted[name];(dest/name).write_bytes(body);found.add(name)
 assert found==set(wanted)
for row in json.loads((p/'MODEL_INPUT_VALIDATION.json').read_text()):
 for filename,digest in row['files'].items():
  path=Path(hf_hub_download(row['model'],filename,revision=row['revision']));assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
print('Pinned source CSV, 1000 images and all checkpoint files verified')
