"""Fetch a fixed independent LIDC-derived evaluation subset from its publisher.

Only the first two ground-truth HDF5 members (256 official shuffled test
images) are downloaded by HTTP byte ranges. No scores are used for selection.
ZIP CRC and local SHA-256 are recorded; the entire archive is not downloaded.
"""
from ..paths import DATA
import io
import json
import hashlib
from pathlib import Path
import zipfile
import argparse

import requests

DEST=DATA/'downloads/lidc_retrospective'
URL='https://zenodo.org/api/records/3384092/files/ground_truth_test.zip/content'
SIZE=1582139537


class RemoteZip(io.RawIOBase):
    def __init__(self,url=URL,size=SIZE):
        self.pos=0;self.session=requests.Session();self.requests=[]
        self.url=url;self.size=size
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if not n:return b''
        start=self.pos;end=start+n-1
        r=self.session.get(self.url,params={'range_request':f'{start}-{end}'},headers={'Range':f'bytes={start}-{end}'},timeout=(20,120))
        r.raise_for_status()
        if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
            raise RuntimeError('Server did not honor requested byte range.')
        payload=r.content
        assert len(payload)==n
        self.pos+=n;self.requests.append([start,end,n])
        return payload


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['test','validation'],default='test');args=p.parse_args()
    split=args.split
    dest=DEST if split=='test' else DEST.parent/'lidc_confirmation'
    url=f'https://zenodo.org/api/records/3384092/files/ground_truth_{split}.zip/content'
    size=SIZE if split=='test' else 1567086812
    dest.mkdir(parents=True,exist_ok=True)
    remote=RemoteZip(url,size);records=[]
    with zipfile.ZipFile(remote) as z:
        names=[n for n in z.namelist() if Path(n).name in [f'ground_truth_{split}_000.hdf5',f'ground_truth_{split}_001.hdf5']]
        assert len(names)==2,names
        for name in sorted(names):
            target=dest/Path(name).name
            if not target.exists():
                print('Downloading',name,flush=True)
                content=z.read(name)  # zipfile checks member CRC.
                target.write_bytes(content)
            info=z.getinfo(name)
            records.append({'member':name,'file':str(target),'zip_crc32':info.CRC,'size':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
            print('Saved',target.name,target.stat().st_size,flush=True)
    patient_url=f'https://zenodo.org/api/records/3384092/files/patient_ids_rand_{split}.csv/content'
    r=requests.get(patient_url,timeout=30);r.raise_for_status()
    (dest/f'patient_ids_rand_{split}.csv').write_bytes(r.content)
    constants_url='https://raw.githubusercontent.com/jleuschn/dival/master/dival/util/constants.py'
    r=requests.get(constants_url,timeout=30);r.raise_for_status()
    (dest/'publisher_constants.py.txt').write_text(r.text)
    manifest={'publisher':'Zenodo LoDoPaB-CT v1.0.0, DOI 10.5281/zenodo.3384092',
              'archive_url':url,'archive_size':size,'split':split,
              'subset':f'first 256 images in the official shuffled {split} ordering, fixed before inference',
              'members':records,'patient_ids_url':patient_url,'constants_url':constants_url,
              'range_requests':remote.requests,'whole_archive_md5_checked':False,
              'task_scope':'Only source reference images are used; sparse-view measurements will be generated with the unchanged project fan-beam operator, not the official LoDoPaB observation task.'}
    (dest/'download_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'downloaded_members':len(records),'bytes_requested':sum(r[2] for r in remote.requests)},indent=2))


if __name__=='__main__':main()
