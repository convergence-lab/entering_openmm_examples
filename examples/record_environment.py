"""利用可能な環境情報だけをJSONへ記録する。"""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.out.exists(): p.error('output already exists')
    data=dict(recorded_at=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),python=platform.python_version(),packages={})
    for name in ['torch','torchvision','mmcv','mmengine','mmdet','mmpose','mmdeploy','onnx','onnxruntime','tensorrt']:
        try:data['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:data['packages'][name]=None
    for name, cmd in [('nvidia-smi',['nvidia-smi']),('nvcc',['nvcc','--version']),('nvpmodel',['nvpmodel','-q'])]:
        if shutil.which(cmd[0]):
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
                data[name]=dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
            except subprocess.TimeoutExpired:data[name]=dict(error='timeout')
    for label,path in [('l4t','/etc/nv_tegra_release'),('jetson_model','/proc/device-tree/model')]:
        if Path(path).is_file(): data[label]=Path(path).read_text().replace('\u0000','').strip()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(args.out)


if __name__ == '__main__': main()
