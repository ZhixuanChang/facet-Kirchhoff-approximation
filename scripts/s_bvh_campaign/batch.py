"""Run frozen child-process requests sequentially on one device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('requests',type=Path)
    p.add_argument('--after',type=Path)
    args=p.parse_args()
    if args.after:
        dependencies=json.loads(args.after.read_text())
        while True:
            pending=False
            for dependency in dependencies:
                argv=dependency['arguments'];folder=Path(argv[argv.index('--output')+1])
                if not (folder/'manifest.json').exists():pending=True;continue
                status=json.loads((folder/'result.json').read_text())['status']
                if status!='completed':raise RuntimeError(f'Dependency {folder}: {status}')
            if not pending:break
            time.sleep(5)
    requests=json.loads(args.requests.read_text())
    for request in requests:
        command=[sys.executable,'-m',request['module'],*request['arguments']]
        log=Path(request['log']); log.parent.mkdir(parents=True,exist_ok=True)
        print(json.dumps(dict(event='start',log=str(log),command=command)),flush=True)
        started=time.perf_counter()
        with log.open('x') as stream:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        print(json.dumps(dict(event='finish',log=str(log),code=result.returncode,
                              seconds=time.perf_counter()-started)),flush=True)
        if result.returncode: raise SystemExit(result.returncode)


if __name__=='__main__': main()
