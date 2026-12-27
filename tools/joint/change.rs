fn export_change_registration(ccs: &Ccs, layout: &Layout, id: u64) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};

    let dir = std::env::var_os("CHANGE_REGISTRATION").unwrap();
    let path = std::path::Path::new(&dir).join(std::format!("{id}.bin"));
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    let (head, spans) = layout.spans().expect("registered spans");
    out.write_all(&((head + spans.len()) as u64).to_le_bytes())?;
    out.write_all(&[0])?;
    out.write_all(&std::vec![41; head - 1])?;
    for span in spans {
        out.write_all(&[match span {
            crate::Span::Lane => 1,
            crate::Span::Field => 41,
        }])?;
    }
    for matrix in ccs.matrices() {
        out.write_all(&(matrix.len() as u64).to_le_bytes())?;
        for cell in matrix {
            out.write_all(&cell.row.to_le_bytes())?;
            out.write_all(&cell.col.to_le_bytes())?;
            out.write_all(&cell.val.get().to_le_bytes())?;
        }
    }
    out.flush()
}
