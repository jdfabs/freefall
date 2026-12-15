//! OpenAI-compatible HTTP model (llama-server, vLLM, Ollama) for `--brain local`.
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use crate::{
    options::{LocalCoords, Options},
    protocol::Screen,
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Token budget multiplier when the first step is allowed to think.
const THINKING_TOKENS: u32 = 4;

pub struct LocalClient {
    http: reqwest::Client,
    url: String,
    model: String,
    max_tokens: u32,
    temperature: f64,
    json_schema: bool,
    thinking: bool,
    /// Messages of the step in flight (user turn, then bad reply and feedback pairs).
    current: Vec<Value>,
    last_reply: Option<String>,
}

impl LocalClient {
    pub fn new(opts: &Options) -> Result<Self> {
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(REQUEST_TIMEOUT)
                .build()?,
            url: format!("{}/chat/completions", opts.local_url.trim_end_matches('/')),
            model: opts.local_model.clone(),
            max_tokens: opts.local_max_tokens,
            temperature: opts.local_temperature,
            json_schema: !opts.no_local_json_schema,
            thinking: false,
            current: Vec::new(),
            last_reply: None,
        })
    }

    pub fn reset(&mut self) {
        self.thinking = false;
        self.current.clear();
        self.last_reply = None;
    }

    /// Allows reasoning for the next request step only.
    pub fn set_thinking(&mut self, on: bool) {
        self.thinking = on;
    }

    /// Sends one step. A screenshot starts a fresh conversation: the progress log in
    /// the text part is the model's only memory, so old replies and images are not
    /// replayed.
    pub async fn ask(&mut self, system: &str, content: Vec<Value>) -> Result<String> {
        let has_image = content.iter().any(|b| b["type"] == "image");
        if has_image {
            self.last_reply = None;
            self.current = vec![json!({"role":"user","content":to_openai_content(&content)})];
        } else {
            if let Some(bad) = self.last_reply.take() {
                self.current.push(json!({"role":"assistant","content":bad}));
            }
            self.current
                .push(json!({"role":"user","content":to_openai_content(&content)}));
        }
        let body = self.payload(system);
        let reply = match self.post(&body).await {
            // A server that cannot compile the schema answers 400; retry once without it.
            Err(e) if self.json_schema && format!("{e:#}").starts_with("Local model error 400") => {
                self.json_schema = false;
                let body = self.payload(system);
                self.post(&body).await?
            }
            other => other?,
        };
        self.last_reply = Some(reply.clone());
        Ok(reply)
    }

    fn payload(&self, system: &str) -> Value {
        let mut messages = vec![json!({"role":"system","content":system})];
        messages.extend(self.current.iter().cloned());
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": if self.thinking { self.max_tokens * THINKING_TOKENS } else { self.max_tokens },
            "temperature": self.temperature,
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        });
        if self.json_schema {
            body["response_format"] = json!({"type":"json_schema","json_schema":{
                "name":"reply","strict":true,"schema":reply_schema()}});
        }
        body
    }

    async fn post(&self, body: &Value) -> Result<String> {
        let response = self
            .http
            .post(&self.url)
            .json(body)
            .send()
            .await
            .with_context(|| format!("Cannot reach the local model at {}", self.url))?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            bail!(
                "Local model error {status}: {}",
                text.chars().take(300).collect::<String>()
            );
        }
        let value: Value = serde_json::from_str(&text).context("Local model sent invalid JSON")?;
        let reply = value["choices"][0]["message"]["content"]
            .as_str()
            .context("Local model reply has no content")?;
        Ok(strip_think(reply))
    }
}

/// JSON schema for a reply. `done` is required so the model must decide every step.
pub fn reply_schema() -> Value {
    json!({
        "type":"object",
        "properties":{
            "say":{"type":"string"},
            "commands":{"type":"array","items":{
                "type":"object",
                "properties":{
                    "type":{"type":"string","enum":super::claude::COMMANDS},
                    "x":{"type":"number"},"y":{"type":"number"},
                    "button":{"type":"string"},"count":{"type":"integer"},
                    "from":{"type":"object"},"to":{"type":"object"},
                    "dx":{"type":"number"},"dy":{"type":"number"},
                    "text":{"type":"string"},"key":{"type":"string"},
                    "seconds":{"type":"number"},"tool":{"type":"string"},
                    "points":{"type":"array"},"color":{"type":"string"},
                    "size":{"type":"number"}
                },
                "required":["type"]
            }},
            "plan":{"type":"array","items":{"type":"string"}},
            "done":{"type":"boolean"}
        },
        "required":["say","commands","done"]
    })
}

/// Converts Claude-format content blocks to OpenAI chat content parts.
pub fn to_openai_content(blocks: &[Value]) -> Vec<Value> {
    blocks
        .iter()
        .filter_map(|b| match b["type"].as_str()? {
            "image" => {
                let media = b["source"]["media_type"].as_str().unwrap_or("image/jpeg");
                let data = b["source"]["data"].as_str()?;
                Some(json!({"type":"image_url","image_url":{"url":format!("data:{media};base64,{data}")}}))
            }
            "text" => Some(json!({"type":"text","text":b["text"].as_str()?})),
            _ => None,
        })
        .collect()
}

/// Removes `<think>...</think>` sections (and an unterminated trailing one).
pub fn strip_think(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        match rest[start..].find("</think>") {
            Some(end) => rest = &rest[start + end + "</think>".len()..],
            None => return out.trim().to_owned(),
        }
    }
    out.push_str(rest);
    // A template that opens the think block in the prompt only emits the closing tag.
    match out.rfind("</think>") {
        Some(i) => out[i + "</think>".len()..].trim().to_owned(),
        None => out.trim().to_owned(),
    }
}

fn norm(value: &mut Value, extent: u32) {
    if let Some(n) = value.as_f64() {
        let px = (n * f64::from(extent) / 1000.0)
            .round()
            .clamp(0.0, f64::from(extent) - 1.0);
        *value = json!(px);
    }
}

fn norm_point(p: &mut Value, sent: Screen) {
    match p {
        Value::Object(_) => {
            if let Some(v) = p.get_mut("x") {
                norm(v, sent.width);
            }
            if let Some(v) = p.get_mut("y") {
                norm(v, sent.height);
            }
        }
        Value::Array(a) if a.len() >= 2 => {
            norm(&mut a[0], sent.width);
            norm(&mut a[1], sent.height);
        }
        Value::String(s) => {
            let parsed = s.split_once(',').and_then(|(x, y)| {
                Some((x.trim().parse::<f64>().ok()?, y.trim().parse::<f64>().ok()?))
            });
            if let Some((x, y)) = parsed {
                let (mut x, mut y) = (json!(x), json!(y));
                norm(&mut x, sent.width);
                norm(&mut y, sent.height);
                *s = format!(
                    "{},{}",
                    x.as_f64().unwrap_or_default(),
                    y.as_f64().unwrap_or_default()
                );
            }
        }
        _ => {}
    }
}

/// Converts a command from 0-1000 normalised coordinates to screenshot pixels.
pub fn denormalise_command(cmd: &mut Value, sent: Screen) {
    match cmd["type"].as_str().unwrap_or_default() {
        "computer.click" | "computer.move" => norm_point(cmd, sent),
        "computer.drag" => {
            for end in ["from", "to"] {
                if let Some(p) = cmd.get_mut(end) {
                    norm_point(p, sent);
                }
            }
        }
        "computer.ink" => {
            if let Some(points) = cmd["points"].as_array_mut() {
                for p in points {
                    norm_point(p, sent);
                }
            }
        }
        _ => {}
    }
}

pub fn coords_note(coords: LocalCoords) -> Option<&'static str> {
    match coords {
        LocalCoords::Pixels => None,
        LocalCoords::Norm1000 => Some(
            "Give every x and y as a number from 0 to 1000 across the screenshot (0,0 top-left; 1000,1000 bottom-right), not pixels.",
        ),
    }
}

pub fn validate_options(opts: &Options) -> Result<()> {
    ensure!(!opts.local_url.trim().is_empty(), "--local-url is empty");
    ensure!(
        opts.local_max_tokens >= 1,
        "Use at least one --local-max-tokens"
    );
    ensure!(
        opts.local_temperature.is_finite() && opts.local_temperature >= 0.0,
        "--local-temperature must be zero or more"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    use super::*;

    fn screen() -> Screen {
        Screen {
            width: 1000,
            height: 500,
            ink: false,
        }
    }

    #[test]
    fn converts_image_blocks_to_image_url() {
        let blocks = vec![
            json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}}),
            json!({"type":"text","text":"hi"}),
        ];
        let out = to_openai_content(&blocks);
        assert_eq!(out[0]["image_url"]["url"], "data:image/png;base64,QUJD");
        assert_eq!(out[1], json!({"type":"text","text":"hi"}));
    }

    #[test]
    fn schema_requires_done_and_allows_a_plan() {
        let schema = reply_schema();
        assert_eq!(schema["required"], json!(["say", "commands", "done"]));
        assert_eq!(schema["properties"]["plan"]["type"], "array");
    }

    #[test]
    fn strips_think_tags() {
        assert_eq!(strip_think("<think>a\nb</think>\n{\"x\":1}"), "{\"x\":1}");
        assert_eq!(strip_think("{\"x\":1}"), "{\"x\":1}");
        assert_eq!(strip_think("reasoning</think>{}"), "{}");
        assert_eq!(strip_think("ok<think>never closed"), "ok");
    }

    #[test]
    fn converts_norm1000_coordinates() {
        let mut click = json!({"type":"computer.click","x":500,"y":500});
        denormalise_command(&mut click, screen());
        assert_eq!(
            (click["x"].as_f64(), click["y"].as_f64()),
            (Some(500.0), Some(250.0))
        );
        let mut drag =
            json!({"type":"computer.drag","from":{"x":0,"y":0},"to":{"x":1000,"y":1000}});
        denormalise_command(&mut drag, screen());
        assert_eq!(drag["to"]["x"].as_f64(), Some(999.0));
        assert_eq!(drag["to"]["y"].as_f64(), Some(499.0));
        let mut ink = json!({"type":"computer.ink","points":["100,200",[500,500]]});
        denormalise_command(&mut ink, screen());
        assert_eq!(ink["points"][0], "100,100");
        assert_eq!(ink["points"][1][1].as_f64(), Some(250.0));
        let mut scroll = json!({"type":"computer.scroll","dy":-120});
        denormalise_command(&mut scroll, screen());
        assert_eq!(scroll["dy"], -120);
    }

    #[tokio::test]
    async fn talks_to_a_fake_openai_endpoint() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let server = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for (code, reply) in [
                (400, "bad"),
                (200, "<think>x</think>first"),
                (200, "second"),
            ] {
                let (mut sock, _) = listener.accept().await?;
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                let body = loop {
                    let n = sock.read(&mut chunk).await?;
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf).into_owned();
                    if let Some((head, body)) = text.split_once("\r\n\r\n") {
                        let len = head
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                            })
                            .unwrap_or(0);
                        if body.len() >= len || n == 0 {
                            break body.to_owned();
                        }
                    }
                };
                bodies.push(serde_json::from_str::<Value>(&body)?);
                let payload = json!({"choices":[{"message":{"content":reply}}]}).to_string();
                sock.write_all(format!("HTTP/1.1 {code} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}", payload.len()).as_bytes()).await?;
            }
            anyhow::Ok(bodies)
        });
        let url = format!("http://127.0.0.1:{port}/v1");
        let opts = Options::try_parse_from(["freefall", "--brain", "local", "--local-url", &url])?;
        let mut client = LocalClient::new(&opts)?;
        let image = json!({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"QUJD"}});
        let reply = client
            .ask("SYS", vec![image, json!({"type":"text","text":"go"})])
            .await?;
        assert_eq!(reply, "first");
        let reply = client
            .ask("SYS", vec![json!({"type":"text","text":"fix"})])
            .await?;
        assert_eq!(reply, "second");
        let bodies = server.await??;
        assert_eq!(
            bodies[0]["messages"][0],
            json!({"role":"system","content":"SYS"})
        );
        assert_eq!(bodies[0]["messages"][1]["content"][0]["type"], "image_url");
        assert_eq!(bodies[0]["response_format"]["type"], "json_schema");
        assert_eq!(
            bodies[0]["response_format"]["json_schema"]["schema"]["required"],
            json!(["say", "commands", "done"])
        );
        assert!(bodies[1].get("response_format").is_none());
        assert!(bodies[2].get("response_format").is_none());
        assert_eq!(bodies[0]["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(bodies[0]["stream"], false);
        let retry = bodies[2]["messages"].as_array().unwrap();
        assert_eq!(retry.len(), 4);
        assert_eq!(retry[2], json!({"role":"assistant","content":"first"}));
        Ok(())
    }
}
