//! Inspect and delete locally recorded usage episodes. Nothing here uploads anything.
use std::{collections::BTreeMap, path::PathBuf};

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use freefall::recorder::store;
use serde_json::Value;

#[derive(Parser)]
#[command(
    name = "freefall-data",
    about = "Manage recorded freefall usage episodes"
)]
struct Cli {
    /// Episodes directory (default: $FREEFALL_EPISODES_DIR or ~/.local/share/freefall/episodes).
    #[arg(long, global = true, value_name = "DIR")]
    dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List episodes, oldest first.
    List,
    /// Print an episode's metadata and every record.
    Show { id: String },
    /// Summarise an episode's requests, steps and outcomes.
    Review { id: String },
    /// Delete one episode.
    Delete { id: String },
    /// Delete every episode.
    Purge {
        /// Confirm deleting all recorded episodes.
        #[arg(long)]
        yes: bool,
    },
    /// Print the episodes directory.
    Path,
}

fn review(root: &std::path::Path, id: &str) -> Result<()> {
    let meta = store::meta(root, id)?;
    let dir = root.join(id);
    let records = store::read_jsonl(&dir.join("steps.jsonl"));
    println!(
        "{id}: brain {} model {} prompt {}",
        meta["brain"].as_str().unwrap_or("?"),
        meta["model"].as_str().unwrap_or("-"),
        meta["prompt_version"].as_str().unwrap_or("-"),
    );
    let mut requests: BTreeMap<u64, (Vec<&Value>, Vec<&Value>)> = BTreeMap::new();
    for r in &records {
        let Some(req) = r["request_id"].as_u64() else {
            continue;
        };
        let entry = requests.entry(req).or_default();
        if r["kind"] == "step" {
            entry.0.push(r);
        } else if r["kind"] == "outcome" {
            entry.1.push(r);
        }
    }
    for (req, (steps, outcomes)) in &requests {
        let text = steps
            .first()
            .and_then(|s| s["request"]["text"].as_str())
            .unwrap_or("[redacted]");
        println!("request {req}: {text:?}");
        for s in steps {
            let shot = s["screenshot"].as_str().unwrap_or("(no screenshot)");
            let kinds: Vec<&str> = s["commands"]
                .as_array()
                .map(|c| c.iter().filter_map(|c| c["type"].as_str()).collect())
                .unwrap_or_default();
            println!(
                "  step {} [{}] privacy={} {} commands={:?} {}",
                s["step"],
                s["label_source"].as_str().unwrap_or("?"),
                s["privacy"].as_str().unwrap_or("?"),
                if s["escalated_no_label"] == true {
                    "escalated"
                } else {
                    ""
                },
                kinds,
                shot,
            );
        }
        for o in outcomes {
            println!(
                "  outcome {} = {}{}",
                o["type"].as_str().unwrap_or("?"),
                o["value"],
                o["detail"]
                    .as_str()
                    .map(|d| format!(" ({d})"))
                    .unwrap_or_default(),
            );
        }
    }
    println!("screenshots: {}", dir.join("shots").display());
    Ok(())
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let root = cli.dir.unwrap_or_else(store::episodes_dir);
    match cli.command {
        Command::List => {
            for s in store::list(&root)? {
                println!(
                    "{}  {} steps  {} requests  {} {}",
                    s.id,
                    s.steps,
                    s.requests,
                    s.brain,
                    s.model.as_deref().unwrap_or("")
                );
            }
        }
        Command::Show { id } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&store::meta(&root, &id)?)?
            );
            for record in store::read_jsonl(&root.join(&id).join("steps.jsonl")) {
                println!("{record}");
            }
        }
        Command::Review { id } => review(&root, &id)?,
        Command::Delete { id } => {
            store::delete(&root, &id)?;
            println!("Deleted {id}");
        }
        Command::Purge { yes } => {
            if !yes {
                bail!(
                    "This deletes every recorded episode in {}. Re-run with --yes.",
                    root.display()
                );
            }
            println!("Deleted {} episodes", store::purge(&root)?);
        }
        Command::Path => println!("{}", root.display()),
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("freefall-data: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
