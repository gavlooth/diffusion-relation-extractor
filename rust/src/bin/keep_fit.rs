//! H165: fit the keep network on the model's own trajectories of trusted training documents,
//! into a bundle copy (`train::keep_fit::command`).
fn main() {
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    match diffusion_relation_extractor::train::keep_fit::command(&args) {
        Ok(report)=>println!("{report}"),
        Err(error)=>{eprintln!("{error}");std::process::exit(1);}
    }
}
