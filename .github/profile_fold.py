from pathlib import Path

root = Path("crates/protogalattice/src")


def instrument(file, start, stages):
    path = root / file
    before, section = path.read_text().split(start, 1)
    for index, (needle, label) in enumerate(stages):
        offset = section.index(needle)
        pos = section.rfind("\n", 0, offset) + 1
        code = 'let clock = std::time::Instant::now();'
        if index:
            code = ('std::eprintln!("STAGE {:?} ' + label + ' {}", std::thread::current().id(), '
                    'clock.elapsed().as_micros()); ' + code)
        if file == "compress/prover.rs":
            code += ' std::eprintln!("RSS ' + label + ' {:?}", std::fs::read_to_string("/proc/self/status").unwrap().lines().filter(|l| l.starts_with("VmRSS:") || l.starts_with("VmHWM:")).collect::<Vec<_>>());'
        if index == len(stages) - 1:
            code = code.split(' let clock')[0]
        section = section[:pos] + code + '\n' + section[pos:]
    path.write_text(before + start + section)


instrument("prover/step.rs", "fn prove_step(", [
    ("let key = setup", ""),
    ("let (mut kernels, rows)", "open"),
    ("let pp = key", "commit"),
    ("let (input_state, output_state)", "sum_and_claims"),
    ("kernels.next_witness", "self_check"),
    ("*acc = next", "next_witness"),
])
instrument("prover/step.rs", "fn prove_on<", [
    ("let shape = key", ""),
    ("let claims = kernels", "sumcheck"),
    ("let n = shape", "claims"),
])
instrument("lifecycle/run.rs", "pub fn step(&mut self,", [
    ("let setup:", ""),
    ("let bundle = self.last", "block"),
    ("let fold = self.last", "fold"),
    ("self.last = Some(Pending", "assignment"),
])
instrument("lifecycle/compressed/prove.rs", "pub fn compress_lane_ivc(", [
    ("let mut groups", ""),
    ("let committed = {", "prepare_fresh"),
    ("let witnesses = runs", "witness_commit"),
    ("Ok(CompressedFinalProof { runs: parts.into_iter()", "prove_prepared"),
])
instrument("compress/prover.rs", "pub(crate) fn prove_prepared(", [
    ("let verification =", ""),
    ("let running_named =", "fresh"),
    ("let inverse_committed =", "inverses"),
    ("let live = self.verified_live", "inverse_commit"),
    ("let fold = ||", "verified_live"),
    ("let folded = folded?", "fold_and_prepare"),
    ("let lookup_tails =", "assemble"),
    ("let inverse_values =", "main_sumcheck"),
    ("let uses = Uses", "inverse_values"),
    ("let opening = self.key.akita.open", "key_product"),
    ("Ok(Proof {", "opening"),
])
instrument("joint/prove.rs", "if split_cpu {", [
    ("let start = Instant", ""),
    ("let elapsed = start", "batch_commit"),
])
