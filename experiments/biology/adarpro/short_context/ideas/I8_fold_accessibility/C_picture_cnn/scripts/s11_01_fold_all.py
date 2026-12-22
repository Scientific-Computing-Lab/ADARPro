"""EternaFold CLI support."""
import os, re, sys
from pathlib import Path
ENV = Path(os.getenv("ETERNAFOLD_PREFIX",sys.prefix))
EB = ENV / "bin"
RNASTRUCT_DATA = ENV / "share"
ETERNA_PARAMS = ENV / "lib" / "eternafold-lib" / "parameters" / "EternaFoldParams.v1"

def tool_env(tmp: str) -> dict:
    e = dict(os.environ)
    e.update({"PATH": f"{EB}:{e.get('PATH', '')}", "DATAPATH": str(RNASTRUCT_DATA) + "/", "TMPDIR": tmp,
              "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "OMPI_MCA_mpi_yield_when_idle": "1", "OMPI_MCA_plm_ssh_agent": "false"})
    return e

def db_pairs(db: str) -> list[tuple[int, int]]:
    """Pairs (0-based, i < j) from a dot-bracket string. Each bracket type is matched on its own stack; any other
    character is unpaired. Pseudoknots written with [] {} <> come through as crossing pairs (handled in s11_02)."""
    stacks = {"(": [], "[": [], "{": [], "<": []}
    close = {")": "(", "]": "[", "}": "{", ">": "<"}
    out = []
    for i, ch in enumerate(db):
        if ch in stacks:
            stacks[ch].append(i)
        elif ch in close:
            st = stacks[close[ch]]
            if not st:
                raise ValueError(f"unbalanced {ch!r} at {i}")
            out.append((st.pop(), i))
    if any(stacks.values()):
        raise ValueError("unclosed bracket")
    return sorted(out)

def last_db_line(text: str, n: int) -> tuple[str, str]:
    """The last line whose first token is a structure of length n (characters . ( ) [ ] { } < >); returns
    (structure, rest of line)."""
    for line in reversed(text.splitlines()):
        tok = line.strip().split(" ", 1)
        if tok and len(tok[0]) == n and re.fullmatch(r"[.()\[\]{}<>]+", tok[0]):
            return tok[0], (tok[1].strip() if len(tok) > 1 else "")
    raise ValueError(f"no structure line of length {n} in output")
