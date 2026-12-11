//! The public verifier's whole-run claim checks against DR-037's golden run
//! (`vectors/memory_run/`). `verify_transaction` checks each run's claim before Starstream's checks
//! and the argument, so a forged claim is refused there whatever the proof's bytes. Each forger
//! below recomputes every digest it controls, the step run's `z_0` and `z_n` and the close's
//! statement, from its own inputs; each of `whole_run_checks`' five rejections still refuses it,
//! because the verifier computes the start carry and `D_init` from its own plan.

use pgl_starstream::{Coroutine, EntryCall, TransactionReject, TransactionRun, TransactionRuns, TransactionStatement, verify_transaction};
use protogalattice::compress::VerificationKey;
use protogalattice::{CloseWords, Fq, IvcRun, LaneAssembly, LaneIvcKey, LeanBlock, MemoryGeometry, MemoryPlan, Package, Span, WholeRunClaim, WholeRunReject, claim_digest, run_state_digest};
use serde_json::Value;

const SEED: [u8; 32] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];

fn num(v: &Value) -> usize {
    v.as_u64().expect("a count") as usize
}

fn field(v: &Value) -> Vec<Fq> {
    v.as_array().expect("words").iter().map(|w| Fq::from_canonical(w.as_u64().expect("a word")).expect("canonical")).collect()
}

fn digest(v: &Value) -> [Fq; 4] {
    field(v).try_into().expect("four words")
}

fn words(bytes: &[u8]) -> Vec<Fq> {
    bytes.as_chunks::<8>().0.iter().map(|b| Fq::reduce(u64::from_le_bytes(*b))).collect()
}

fn plan_of(meta: &Value, rom: Vec<u32>) -> MemoryPlan {
    let g = |k: &str| num(&meta["geometry"][k]);
    let geometry = MemoryGeometry { r: g("r"), mu: g("mu"), w_ts: g("w_ts"), b_ops: g("b_ops"), b_scan: g("b_scan"), n: g("n"), s_max: g("s_max") };
    MemoryPlan::new(geometry, rom, image(meta, "ram")).expect("a plan")
}

fn image(meta: &Value, key: &str) -> Vec<u32> {
    meta[key].as_array().expect("an image").iter().map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()).expect("a 32-bit word")).collect()
}

/// A key of v1's `F'` with the golden close block on its spans. The claim checks never read it.
fn key(meta: &Value, plan: &MemoryPlan) -> LaneIvcKey {
    let (ccs, witness, inputs) = pgl_testvec::circuit_files(&pgl_testvec::lane_package_meta());
    let fprime = Package::from_bytes(&ccs, &witness, inputs).expect("v1's F'");
    let spans: Vec<(Span, usize)> = meta["close"]["spans"].as_array().expect("the spans").iter().map(|r| (if r["span"] == "lane" { Span::Lane } else { Span::Field }, num(&r["len"]))).collect();
    let file = |f: &str| pgl_testvec::package_file(meta, &format!("close_{f}"));
    let width = num(&meta["step"]["layout"]["app_width"]);
    let block = LeanBlock::from_bytes(&file("ccs"), &file("witness"), &file("next"), CloseWords::new(*plan.geometry()).count(width), &spans).expect("the close block");
    let close_spans = block.spans().to_vec();
    LaneIvcKey::new(LaneAssembly::new(fprime, block, &close_spans).expect("the close block fits v1"), SEED)
}

/// The golden run's two IVC statements and its claim.
struct Golden {
    n: usize,
    run: IvcRun,
    close: IvcRun,
    initial: Vec<Fq>,
    final_state: Vec<Fq>,
    final_ts: Fq,
    final_root: [Fq; 4],
}

impl Golden {
    fn new(meta: &Value) -> Golden {
        let (run, statement) = (&meta["run"], &meta["run"]["statement"]);
        let blocks = run["blocks"].as_array().expect("the blocks");
        Golden {
            n: num(&meta["step"]["layout"]["steps"]),
            run: IvcRun { steps: blocks.len() as u32, z0: digest(&run["start"]), zn: digest(&blocks[blocks.len() - 1]["z_out"]) },
            close: IvcRun { steps: 1, z0: digest(&run["close"]["z_in"]), zn: digest(&run["close"]["z_out"]) },
            initial: field(&statement["initial"]),
            final_state: field(&statement["final"]),
            final_ts: Fq::reduce(statement["final_ts"].as_u64().expect("a timestamp")),
            final_root: digest(&statement["final_root"]),
        }
    }

    fn claim(&self) -> WholeRunClaim<'_> {
        WholeRunClaim { initial: &self.initial, final_state: &self.final_state, final_ts: self.final_ts, final_root: self.final_root }
    }
}

/// What the verifier holds of a run beside its statements: its keys, its program and its names.
struct Node<'a> {
    key: &'a LaneIvcKey,
    plan: &'a MemoryPlan,
    names: &'a [String],
    n: usize,
}

impl<'a> Node<'a> {
    fn run(&self, run: IvcRun, close: IvcRun, claim: WholeRunClaim<'a>) -> TransactionRun<'a> {
        TransactionRun { key: self.key, close_key: self.key, n: self.n, plan: self.plan, names: self.names, run, close, claim }
    }
}

#[test]
fn a_forged_claim_fails_at_the_public_verifier_with_every_hash_recomputed() {
    let meta = pgl_testvec::memory_run_meta();
    let plan = plan_of(&meta, image(&meta, "rom"));
    let key = key(&meta, &plan);
    let pinned = VerificationKey::new(&SEED, key.lane_key().shape().m()).expect("the pinned key of v1's blocks");
    let golden = Golden::new(&meta);
    let names = vec!["s0".to_owned(), "s1".to_owned()];
    let statement = TransactionStatement { entry: EntryCall { script: [0; 8], arguments: [0; 4] }, inputs: vec![], outputs: vec![] };
    let node = Node { key: &key, plan: &plan, names: &names, n: golden.n };
    let run = |run: IvcRun, close: IvcRun, claim| node.run(run, close, claim);
    let honest = run(golden.run, golden.close, golden.claim());
    let verify = |forged: TransactionRun<'_>| {
        let runs = TransactionRuns { wasm: vec![(Coroutine::Coord(1), honest)], interleaving: forged };
        verify_transaction(&pinned, &statement, &runs, &[])
    };
    assert_eq!(verify(honest), Err(TransactionReject::State { run: 0 }), "the golden claims pass, and Starstream's checks read the state words next");
    let refused = |reject| Err(TransactionReject::Claim { run: 1, reject });

    for steps in [0, 5] {
        assert_eq!(verify(run(IvcRun { steps, ..golden.run }, golden.close, golden.claim())), refused(WholeRunReject::Steps), "{steps} IVC steps of 2, against S_max · N = 8");
    }

    let mut rom = image(&meta, "rom");
    rom[3] ^= 1;
    let own = plan_of(&meta, rom);
    let z0 = run_state_digest(&golden.initial, &own.run_start_words());
    let own_claim = claim_digest(&golden.final_state, golden.final_ts, &golden.final_root, &own.d_init());
    let forged = run(IvcRun { z0, ..golden.run }, IvcRun { zn: own_claim, ..golden.close }, golden.claim());
    assert_eq!(verify(forged), refused(WholeRunReject::Start), "a run under the forger's images, its z_0 from its own start carry");
    let other = [Fq::ONE, Fq::ZERO];
    let z0 = run_state_digest(&other, &plan.run_start_words());
    let forged = run(IvcRun { z0, ..golden.run }, golden.close, WholeRunClaim { initial: &other, ..golden.claim() });
    assert_eq!(verify(forged), Err(TransactionReject::State { run: 0 }), "another initial state with its own z_0 passes the claim checks: a WASM run's initial state is the prover's");

    assert_eq!(verify(run(golden.run, IvcRun { steps: 2, ..golden.close }, golden.claim())), refused(WholeRunReject::CloseSteps), "a close of two steps");

    let close_words = words(&pgl_testvec::package_file(&meta, "close"));
    let mut carry = close_words[9..9 + 23].to_vec();
    carry[1] += Fq::ONE;
    let later_ts = golden.final_ts + Fq::ONE;
    let later = IvcRun { steps: 1, z0: run_state_digest(&golden.final_state, &carry), zn: claim_digest(&golden.final_state, later_ts, &golden.final_root, &plan.d_init()) };
    assert_eq!(verify(run(golden.run, later, WholeRunClaim { final_ts: later_ts, ..golden.claim() })), refused(WholeRunReject::Link), "a later final timestamp, the close's z_0 and z_n recomputed");

    assert_eq!(verify(run(golden.run, IvcRun { zn: own_claim, ..golden.close }, golden.claim())), refused(WholeRunReject::Claim), "a close output under the forger's initial root");
    let mut root = golden.final_root;
    root[0] += Fq::ONE;
    assert_eq!(verify(run(golden.run, golden.close, WholeRunClaim { final_root: root, ..golden.claim() })), refused(WholeRunReject::Claim), "another final root against the proven close");
}
