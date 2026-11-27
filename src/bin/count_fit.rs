//! H091: select trusted training documents, read their pre-opening states, and fit the count law's
//! three layers into a bundle copy (`train::count_fit::command`); H112: `reset` writes a copy whose
//! count network is at its initial values (zero residual), every other tensor byte-identical.
fn main() {
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    match diffusion_relation_extractor::train::count_fit::command(&args) {
        Ok(report)=>println!("{report}"),
        Err(error)=>{eprintln!("{error}");std::process::exit(1);}
    }
}
