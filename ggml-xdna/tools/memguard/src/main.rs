mod cli;
mod guard;
mod jsonl;
mod procfs;

use std::process;

use cli::{help_text, parse_args, ParseOutcome, EXIT_USAGE};

fn main() {
    let exit_code = match parse_args(std::env::args()) {
        Ok(ParseOutcome::Help) => {
            print!("{}", help_text());
            0
        }
        Ok(ParseOutcome::Version) => {
            println!("xdna-memguard {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Ok(ParseOutcome::Run(cfg)) => guard::run(&cfg),
        Err(err) => {
            eprintln!("xdna-memguard: {err}\nUse --help for usage.");
            EXIT_USAGE
        }
    };
    process::exit(exit_code);
}
