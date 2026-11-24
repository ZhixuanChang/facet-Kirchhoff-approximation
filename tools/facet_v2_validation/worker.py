"""Small stdlib-only bootstrap: do not start work before process ownership."""
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    request = json.load(sys.stdin)
    started = time.perf_counter()
    try:
        with Path(request['stdout']).open('wb') as output, Path(request['stderr']).open('wb') as error:
            process = subprocess.Popen(request['command'], cwd=request['cwd'], stdout=output, stderr=error)
            code = process.wait()
        receipt = dict(exit_code=code, child_pid=process.pid)
    except Exception as error:
        code = 1
        receipt = dict(exit_code=code, error_type=type(error).__name__, error_message=str(error))
    receipt['command_seconds'] = time.perf_counter()-started
    json.dump(receipt, sys.stdout)
    sys.stdout.flush()
    return code


if __name__ == '__main__':
    raise SystemExit(main())
