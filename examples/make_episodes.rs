//! Writes sample episodes by running the real local-brain decision loop on the sandbox
//! against a scripted OpenAI-compatible stub. No model, display or network is needed.
//!
//!     cargo run --example make_episodes -- <output-dir>
//!
//! Each session in the output directory is a normal episode (see docs/episode-format.md).
use std::{path::PathBuf, sync::Arc};

use anyhow::{Result, bail};
use clap::Parser;
use freefall::{backend::Backend, brain::claude, options::Options};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::mpsc,
};

/// Serves `replies` in order, one chat completion per connection, then repeats the last.
async fn stub(replies: Vec<String>) -> Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://127.0.0.1:{}/v1", listener.local_addr()?.port());
    let replies = Arc::new(replies);
    tokio::spawn(async move {
        let mut n = 0;
        while let Ok((mut sock, _)) = listener.accept().await {
            let reply = replies[n.min(replies.len() - 1)].clone();
            n += 1;
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 16384];
                loop {
                    let Ok(read) = sock.read(&mut chunk).await else {
                        return;
                    };
                    buf.extend_from_slice(&chunk[..read]);
                    let text = String::from_utf8_lossy(&buf);
                    let Some((head, body)) = text.split_once("\r\n\r\n") else {
                        if read == 0 {
                            return;
                        }
                        continue;
                    };
                    let len = head
                        .lines()
                        .find_map(|l| {
                            l.to_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap_or(0))
                        })
                        .unwrap_or(0usize);
                    if body.len() >= len || read == 0 {
                        break;
                    }
                }
                let payload = json!({"choices":[{"message":{"content":reply}}]}).to_string();
                let _ = sock
                    .write_all(format!("HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}", payload.len()).as_bytes())
                    .await;
            });
        }
    });
    Ok(url)
}

fn click(x: u32, y: u32, done: bool) -> String {
    json!({"say":"","commands":[{"type":"computer.click","x":x,"y":y}],"done":done}).to_string()
}

/// One session: scripted model replies and the lines a user would type.
async fn session(replies: Vec<String>, lines: &[&str]) -> Result<()> {
    let url = stub(replies).await?;
    let opts = Options::try_parse_from([
        "freefall",
        "--mode",
        "sandbox",
        "--brain",
        "local",
        "--local-url",
        &url,
        "--record",
        "--prompt",
        "",
    ])?;
    opts.validate()?;
    let mut backend = Backend::open(&opts).await?;
    let (tx, rx) = mpsc::channel(16);
    for line in lines {
        tx.send((*line).to_owned()).await?;
    }
    tx.send("/quit".into()).await?;
    claude::run(&opts, &mut backend, rx).await?;
    Ok(())
}

#[derive(Parser)]
struct Args {
    /// Directory that receives the episode directories.
    out: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;
    // SAFETY: set before any other thread exists.
    unsafe { std::env::set_var(freefall::recorder::store::ENV_DIR, &args.out) };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        // A clean success, explicitly rated good.
        session(
            vec![click(300, 350, false), click(900, 480, true)],
            &["click the left box then the right box", "/good"],
        )
        .await?;
        // A miss followed by a quick rephrase: the first request is labelled reasked.
        session(
            vec![
                click(50, 50, true),
                click(300, 350, false),
                click(900, 480, true),
            ],
            &[
                "press the first button",
                "click the left box then the right box",
            ],
        )
        .await?;
        // A failed and rated-bad attempt that never reaches the targets.
        session(
            vec![click(640, 650, true)],
            &["click the right box", "/bad"],
        )
        .await?;
        anyhow::Ok(())
    })?;
    let count = freefall::recorder::store::list(&args.out)?.len();
    if count == 0 {
        bail!("No episodes were written");
    }
    println!("Wrote {count} episodes to {}", args.out.display());
    Ok(())
}
