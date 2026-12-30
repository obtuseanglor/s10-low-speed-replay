"""Fetch only public simulation data, pinned to the official S10 SDK revision."""
from pathlib import Path
import subprocess, json, xml.etree.ElementTree as ET
REV = '603206852b92bdc9c7214ce55c9b5b28efe434b5'
REPO = 'DeepRoboticsLab/sdk_deploy'
PREFIX = 'src/S10_sdk_deploy/'
ROOT = Path(__file__).resolve().parent.parent / 'cache' / 's10-data'
DESC = 'S10_description/s10_mjcf/'
XML = DESC+'mjcf/S10.xml'
MODEL = 'policy/policy.onnx'

def load(url):
    return subprocess.check_output(['curl','--fail','-sSL','--retry','2','--max-time','30',url])

if __name__ == '__main__':
    tree = json.loads(load(f'https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1'))
    assert tree['sha']==REV and not tree['truncated']
    files = {x['path']:x for x in tree['tree']}
    def fetch(name):
        dest = ROOT/name
        assert ROOT in dest.resolve().parents
        info=files[PREFIX+name]
        def valid(data):
            return len(data)==info['size'] and subprocess.check_output(['git','hash-object','--stdin'],input=data).decode().strip()==info['sha']
        if dest.exists() and valid(dest.read_bytes()): return
        data=load(f'https://raw.githubusercontent.com/{REPO}/{REV}/{PREFIX}{name}')
        if not valid(data): raise ValueError(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    fetch(XML)
    fetch(MODEL)
    names=[m.get('file') for m in ET.parse(ROOT/XML).findall('./asset/mesh')]
    for f in names: fetch(DESC+'meshes/'+f)
    print('Verified XML, policy and',len(names),'mesh files')
