#[path = "../tests/support/create.rs"]
mod create;

use create::{capture, fixture, prover, start};
use pgl_starstream::live::{Statement, Transaction};
use std::{
    env, fs,
    io::{Read, Write},
    path::Path,
};
use zeroize::Zeroizing;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [action, path] = &args[..] else {
        return Err("expected save|resume CHECKPOINT".into());
    };
    let path = Path::new(path);
    let tx = capture();
    let prover = prover(&tx);
    let input = Transaction::history(&tx);
    let starts = tx
        .wasm
        .iter()
        .map(|(id, run)| (*id, start(run)))
        .collect::<Vec<_>>();
    let il = start(&tx.interleaving);
    let statements = [(); 3].map(|_| Statement::history(&tx.digest, &tx.statement, &starts, &il));
    if action == "save" {
        let mut run = prover.start();
        run.push(&input)?;
        run.push(&input)?;
        let proof = run.compress()?;
        prover.verifier().verify(&statements[..2], &proof)?;
        let mut bytes = run.checkpoint()?;
        let mut options = fs::File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options.open(path)?.write_all(&bytes)?;
        println!("Saved {} bytes after two creates", bytes.len());
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        assert!(prover.resume(&bytes).is_err());
    } else if action == "resume" {
        let mut file = fs::File::open(path)?;
        let mut bytes = Zeroizing::new(vec![0; usize::try_from(file.metadata()?.len())?]);
        file.read_exact(&mut bytes)?;
        let mut run = prover.resume(&bytes)?;
        drop(bytes);
        run.push(&input)?;
        let proof = run.compress()?;
        prover.verifier().verify(&statements, &proof)?;
        let expected = fixture("joint.bin");
        if proof.joint != expected {
            return Err("resumed proof differs from Lean".into());
        }
        println!("All {} proof bytes match Lean", expected.len());
    } else {
        return Err("expected save|resume CHECKPOINT".into());
    }
    Ok(())
}
