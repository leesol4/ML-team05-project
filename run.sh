#!/bin/sh
set -eu
cd "$(dirname "$0")"
xl_python=${BWR_PYTHON:-python3}
if [ -z "${BWR_PYTHON:-}" ] && [ -x .venv/bin/python ]; then
    xl_python=.venv/bin/python
fi
if [ "$(uname -s)" = Darwin ] && [ -z "${DYLD_LIBRARY_PATH:-}" ]; then
    omp=$("$xl_python" -c 'from importlib.util import find_spec; from pathlib import Path; spec = find_spec("sklearn"); print(Path(spec.origin).parent / ".dylibs" if spec else "")')
    if [ -n "$omp" ] && [ -f "$omp/libomp.dylib" ]; then
        export DYLD_LIBRARY_PATH="$omp"
    fi
fi
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl}"
exec "$xl_python" -B -u reproduce_xl.py "$@"
