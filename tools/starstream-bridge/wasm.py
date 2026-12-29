import sys
from pathlib import Path


def extract(path):
    prover = path.read_text()
    for first, end in (("pub struct WasmInstance", "pub struct TransactionProof"),
                       ("struct WasmInput", "struct NativeExecution")):
        start = prover.index(first)
        print(prover[start:prover.index(end, start)])
    start = prover.index("    fn wasm(&mut self")
    end = prover.index("#[derive(Default)]\nstruct WasmTemplates", start)
    print("impl Applications {")
    print(prover[start:end])


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
