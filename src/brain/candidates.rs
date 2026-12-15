//! Candidate UI elements for the `--brain jev` decider.
//!
//! Primary source: the AT-SPI tree of the focused window, read by a short `python3` script
//! (PyGObject `Atspi`) with window-relative extents plus the window origin from Hyprland.
//! Fallback: OCR text boxes through the optional [`Ocr`] trait (Tesseract is the built-in
//! implementation). Both are best effort: a missing tool yields no candidates, never an error
//! that stops the session.
use std::{cmp::Ordering, process::Stdio, time::Duration};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;
use tokio::{io::AsyncWriteExt, process::Command, time::timeout};

/// Most labelled candidates (A-Z then a-z).
pub const MAX_CANDIDATES: usize = 52;
/// Overlap (intersection over union) at or above which two boxes are the same element.
const DUPLICATE_IOU: f64 = 0.5;
/// Longest element name kept, in characters.
const MAX_NAME: usize = 60;
const TOOL_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Atspi,
    Ocr,
}

/// An element before labelling. Boxes are `[x0, y0, x1, y1]` in screenshot pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct RawElement {
    pub role: String,
    pub name: String,
    pub bbox: [f64; 4],
    pub source: Source,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub label: char,
    pub role: String,
    pub name: String,
    pub bbox: [f64; 4],
    pub source: Source,
}

impl Candidate {
    pub fn centre(&self) -> (f64, f64) {
        (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0,
        )
    }

    /// One line of the option list shown to the decider.
    pub fn description(&self) -> String {
        if self.name.is_empty() {
            self.role.clone()
        } else {
            format!("{}: {}", self.role, self.name)
        }
    }
}

/// The label for position `i`: A-Z, then a-z.
pub fn label_for(i: usize) -> Option<char> {
    match i {
        0..=25 => Some((b'A' + i as u8) as char),
        26..=51 => Some((b'a' + (i - 26) as u8) as char),
        _ => None,
    }
}

fn area(b: &[f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

pub fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let union = area(a) + area(b) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn contains(outer: &[f64; 4], x: f64, y: f64) -> bool {
    x >= outer[0] && x <= outer[2] && y >= outer[1] && y <= outer[3]
}

fn clean_name(name: &str) -> String {
    let flat: String = name.split_whitespace().collect::<Vec<_>>().join(" ");
    flat.chars().take(MAX_NAME).collect()
}

/// Merges element lists: drops near-duplicates (IoU at or above 0.5, or an OCR box whose
/// centre lies in an AT-SPI box whose name contains the OCR text), keeps at most `max`
/// (AT-SPI first, then larger boxes), sorts in reading order and assigns labels.
pub fn merge(lists: Vec<Vec<RawElement>>, max: usize) -> Vec<Candidate> {
    let max = max.min(MAX_CANDIDATES);
    let mut kept: Vec<RawElement> = Vec::new();
    let mut all: Vec<RawElement> = lists.into_iter().flatten().collect();
    // Sources first so a precise AT-SPI element wins over its OCR twin; larger first so a
    // container does not hide its own label.
    all.sort_by(|a, b| {
        rank(a.source).cmp(&rank(b.source)).then(
            area(&b.bbox)
                .partial_cmp(&area(&a.bbox))
                .unwrap_or(Ordering::Equal),
        )
    });
    for e in all {
        if area(&e.bbox) < 4.0 {
            continue;
        }
        let (cx, cy) = ((e.bbox[0] + e.bbox[2]) / 2.0, (e.bbox[1] + e.bbox[3]) / 2.0);
        let dup = kept.iter().any(|k| {
            iou(&k.bbox, &e.bbox) >= DUPLICATE_IOU
                || (e.source == Source::Ocr
                    && k.source == Source::Atspi
                    && contains(&k.bbox, cx, cy)
                    && !e.name.is_empty()
                    && k.name.to_lowercase().contains(&e.name.to_lowercase()))
        });
        if !dup {
            kept.push(e);
        }
    }
    kept.truncate(max);
    kept.sort_by(reading_order);
    kept.into_iter()
        .enumerate()
        .filter_map(|(i, e)| {
            Some(Candidate {
                label: label_for(i)?,
                role: e.role,
                name: e.name,
                bbox: e.bbox,
                source: e.source,
            })
        })
        .collect()
}

fn rank(s: Source) -> u8 {
    match s {
        Source::Atspi => 0,
        Source::Ocr => 1,
    }
}

fn reading_order(a: &RawElement, b: &RawElement) -> Ordering {
    let row = |e: &RawElement| (e.bbox[1] / 8.0).floor() as i64;
    row(a)
        .cmp(&row(b))
        .then(a.bbox[0].partial_cmp(&b.bbox[0]).unwrap_or(Ordering::Equal))
        .then(a.bbox[1].partial_cmp(&b.bbox[1]).unwrap_or(Ordering::Equal))
        .then(a.role.cmp(&b.role))
        .then(a.name.cmp(&b.name))
}

/// Window and monitor geometry in compositor (logical) coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub window_at: (f64, f64),
    pub window_size: (f64, f64),
    pub monitor_at: (f64, f64),
    /// Monitor size in logical pixels (physical size divided by the scale).
    pub monitor_size: (f64, f64),
}

impl Geometry {
    /// Builds the geometry from `hyprctl activewindow -j` and `hyprctl monitors -j` output.
    pub fn from_hyprctl(window: &Value, monitors: &Value) -> Result<Self> {
        let pair = |v: &Value| Some((v[0].as_f64()?, v[1].as_f64()?));
        let window_at = pair(&window["at"]).context("window has no position")?;
        let window_size = pair(&window["size"]).context("window has no size")?;
        let id = window["monitor"].as_i64();
        let mon = monitors
            .as_array()
            .context("monitors is not a list")?
            .iter()
            .find(|m| m["id"].as_i64() == id)
            .context("window monitor not found")?;
        let scale = mon["scale"].as_f64().filter(|s| *s > 0.0).unwrap_or(1.0);
        let (mut w, mut h) = (
            mon["width"].as_f64().unwrap_or(0.0),
            mon["height"].as_f64().unwrap_or(0.0),
        );
        // Transforms 1, 3, 5 and 7 swap width and height.
        if mon["transform"].as_i64().unwrap_or(0) % 2 == 1 {
            std::mem::swap(&mut w, &mut h);
        }
        Ok(Self {
            window_at,
            window_size,
            monitor_at: (
                mon["x"].as_f64().unwrap_or(0.0),
                mon["y"].as_f64().unwrap_or(0.0),
            ),
            monitor_size: (w / scale, h / scale),
        })
    }

    /// Maps a window-relative logical box to `[x0, y0, x1, y1]` in a screenshot of
    /// `screen` pixels covering the monitor.
    pub fn to_screenshot(&self, rel: [f64; 4], screen: (u32, u32)) -> [f64; 4] {
        let sx = f64::from(screen.0) / self.monitor_size.0;
        let sy = f64::from(screen.1) / self.monitor_size.1;
        let ox = self.window_at.0 - self.monitor_at.0;
        let oy = self.window_at.1 - self.monitor_at.1;
        [
            (ox + rel[0]) * sx,
            (oy + rel[1]) * sy,
            (ox + rel[2]) * sx,
            (oy + rel[3]) * sy,
        ]
    }
}

#[derive(Deserialize)]
struct AtspiDump {
    elements: Vec<AtspiElement>,
}

#[derive(Deserialize)]
struct AtspiElement {
    role: String,
    #[serde(default)]
    name: String,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    #[serde(default = "yes")]
    showing: bool,
    #[serde(default = "yes")]
    visible: bool,
}

fn yes() -> bool {
    true
}

/// Parses the AT-SPI script output. Extents are window-relative; elements that are not
/// showing, empty, or not inside the window are dropped.
pub fn parse_atspi(json: &str, geometry: &Geometry, screen: (u32, u32)) -> Result<Vec<RawElement>> {
    let dump: AtspiDump = serde_json::from_str(json).context("AT-SPI output is not valid JSON")?;
    let (ww, wh) = geometry.window_size;
    let mut out = Vec::new();
    for e in dump.elements {
        if !e.showing || !e.visible || e.w < 1.0 || e.h < 1.0 {
            continue;
        }
        // Inside the window; elements that are only partly inside are clipped.
        let (x0, y0, x1, y1) = (
            e.x.max(0.0),
            e.y.max(0.0),
            (e.x + e.w).min(ww),
            (e.y + e.h).min(wh),
        );
        if x1 - x0 < 1.0 || y1 - y0 < 1.0 {
            continue;
        }
        // GTK reports unlaid-out widgets at the origin of the window with their natural size.
        if e.x == 0.0 && e.y == 0.0 && e.w <= 1.0 && e.h <= 1.0 {
            continue;
        }
        out.push(RawElement {
            role: e.role.trim().to_lowercase(),
            name: clean_name(&e.name),
            bbox: geometry.to_screenshot([x0, y0, x1, y1], screen),
            source: Source::Atspi,
        });
    }
    Ok(out)
}

/// Reads the AT-SPI tree of the window with this pid (and title) and prints JSON.
pub const ATSPI_SCRIPT: &str = r#"
import json, sys, time
import gi
gi.require_version("Atspi", "2.0")
from gi.repository import Atspi
pid, title = int(sys.argv[1]), sys.argv[2]
MAX_DEPTH, MAX_NODES, BUDGET = 14, 1500, 3.0
ROLES = {"push button","toggle button","check box","radio button","menu item","check menu item",
         "radio menu item","menu","page tab","link","combo box","text","entry","password text",
         "spin button","slider","list item","tree item","table cell","icon","tool bar button",
         "terminal","document web","document frame","label","heading","image","switch"}
start = time.time()
desk = Atspi.get_desktop(0)
app = None
for i in range(desk.get_child_count()):
    a = desk.get_child_at_index(i)
    try:
        if a is not None and a.get_process_id() == pid:
            app = a; break
    except Exception:
        pass
out = []
if app is not None:
    frame = None
    for i in range(app.get_child_count()):
        f = app.get_child_at_index(i)
        if f is None: continue
        try:
            st = f.get_state_set()
            if st.contains(Atspi.StateType.ACTIVE) or (f.get_name() or "") == title:
                frame = f; break
            if frame is None and st.contains(Atspi.StateType.SHOWING): frame = f
        except Exception:
            pass
    nodes = 0
    stack = [(frame, 0)] if frame is not None else []
    while stack and nodes < MAX_NODES and time.time() - start < BUDGET:
        n, d = stack.pop()
        nodes += 1
        try:
            st = n.get_state_set()
            showing = st.contains(Atspi.StateType.SHOWING)
            visible = st.contains(Atspi.StateType.VISIBLE)
            role = n.get_role_name() or ""
            if showing and role in ROLES:
                ext = n.get_component_iface().get_extents(Atspi.CoordType.WINDOW) if n.get_component_iface() else None
                if ext is not None:
                    name = n.get_name() or ""
                    if not name:
                        try:
                            ti = n.get_text_iface()
                            if ti is not None: name = ti.get_text(0, min(80, ti.get_character_count()))
                        except Exception: pass
                    out.append({"role": role, "name": name, "x": ext.x, "y": ext.y, "w": ext.width,
                                "h": ext.height, "showing": showing, "visible": visible})
            if d < MAX_DEPTH and showing:
                for i in range(n.get_child_count() - 1, -1, -1):
                    c = n.get_child_at_index(i)
                    if c is not None: stack.append((c, d + 1))
        except Exception:
            pass
print(json.dumps({"elements": out}))
"#;

async fn run_capture(mut cmd: Command, stdin: Option<&str>) -> Result<Vec<u8>> {
    cmd.stdin(if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);
    let mut child = cmd.spawn().context("cannot start helper")?;
    if let Some(text) = stdin {
        let mut pipe = child.stdin.take().context("no stdin")?;
        pipe.write_all(text.as_bytes()).await?;
    }
    let out = timeout(TOOL_TIMEOUT, child.wait_with_output())
        .await
        .context("helper timed out")??;
    if !out.status.success() {
        bail!("helper exited with {}", out.status);
    }
    Ok(out.stdout)
}

/// AT-SPI candidates for the focused Hyprland window. Errors mean "no AT-SPI here".
pub async fn extract_atspi(screen: (u32, u32)) -> Result<Vec<RawElement>> {
    let mut hypr = Command::new("hyprctl");
    hypr.args(["activewindow", "-j"]);
    let window: Value = serde_json::from_slice(&run_capture(hypr, None).await?)?;
    let mut mons = Command::new("hyprctl");
    mons.args(["monitors", "-j"]);
    let monitors: Value = serde_json::from_slice(&run_capture(mons, None).await?)?;
    let geometry = Geometry::from_hyprctl(&window, &monitors)?;
    let pid = window["pid"].as_i64().context("window has no pid")?;
    let title = window["title"].as_str().unwrap_or_default();
    let mut py = Command::new("python3");
    py.args(["-c", ATSPI_SCRIPT, &pid.to_string(), title]);
    let json = run_capture(py, None).await?;
    parse_atspi(std::str::from_utf8(&json)?, &geometry, screen)
}

/// Text boxes from an image. Implementations are optional: an absent engine returns an error
/// and the caller continues without OCR candidates.
#[allow(async_fn_in_trait)]
pub trait Ocr {
    async fn boxes(&self, image: &[u8]) -> Result<Vec<RawElement>>;
}

/// Tesseract through its command line (`tesseract stdin stdout tsv`).
pub struct Tesseract;

impl Ocr for Tesseract {
    async fn boxes(&self, image: &[u8]) -> Result<Vec<RawElement>> {
        let mut cmd = Command::new("tesseract");
        cmd.args(["stdin", "stdout", "--psm", "11", "tsv"]);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = cmd.spawn().context("tesseract is not installed")?;
        let mut pipe = child.stdin.take().context("no stdin")?;
        let data = image.to_vec();
        let feed = tokio::spawn(async move { pipe.write_all(&data).await });
        let out = timeout(Duration::from_secs(20), child.wait_with_output())
            .await
            .context("tesseract timed out")??;
        let _ = feed.await;
        if !out.status.success() {
            bail!("tesseract exited with {}", out.status);
        }
        Ok(parse_tesseract_tsv(&String::from_utf8_lossy(&out.stdout)))
    }
}

/// Groups Tesseract TSV words into phrases: words on one line closer than 1.2 line heights
/// apart form one box.
pub fn parse_tesseract_tsv(tsv: &str) -> Vec<RawElement> {
    struct Word {
        line: (i64, i64, i64),
        text: String,
        b: [f64; 4],
    }
    let mut words = Vec::new();
    for row in tsv.lines().skip(1) {
        let f: Vec<&str> = row.split('\t').collect();
        if f.len() < 12 || f[0] != "5" {
            continue;
        }
        let num = |i: usize| f[i].parse::<f64>().ok();
        let (Some(l), Some(t), Some(w), Some(h), Some(conf)) =
            (num(6), num(7), num(8), num(9), num(10))
        else {
            continue;
        };
        let text = f[11].trim();
        if text.is_empty() || conf < 40.0 {
            continue;
        }
        let id = |i: usize| f[i].parse::<i64>().unwrap_or(0);
        words.push(Word {
            line: (id(2), id(3), id(4)),
            text: text.to_owned(),
            b: [l, t, l + w, t + h],
        });
    }
    let mut out: Vec<RawElement> = Vec::new();
    let mut cur: Option<(Word, f64)> = None;
    let flush = |cur: &mut Option<(Word, f64)>, out: &mut Vec<RawElement>| {
        if let Some((w, _)) = cur.take() {
            out.push(RawElement {
                role: "text".into(),
                name: clean_name(&w.text),
                bbox: w.b,
                source: Source::Ocr,
            });
        }
    };
    for w in words {
        match &mut cur {
            Some((c, height)) if c.line == w.line && w.b[0] - c.b[2] <= 1.2 * *height => {
                c.text.push(' ');
                c.text.push_str(&w.text);
                c.b = [c.b[0], c.b[1].min(w.b[1]), w.b[2], c.b[3].max(w.b[3])];
            }
            _ => {
                flush(&mut cur, &mut out);
                let h = w.b[3] - w.b[1];
                cur = Some((w, h));
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Scales boxes from the size of the image given to OCR to the screen size.
pub fn scale_elements(elements: &mut [RawElement], from: (u32, u32), to: (u32, u32)) {
    if from == to || from.0 == 0 || from.1 == 0 {
        return;
    }
    let (fx, fy) = (
        f64::from(to.0) / f64::from(from.0),
        f64::from(to.1) / f64::from(from.1),
    );
    for e in elements {
        e.bbox = [
            e.bbox[0] * fx,
            e.bbox[1] * fy,
            e.bbox[2] * fx,
            e.bbox[3] * fy,
        ];
    }
}

/// Which extraction sources to use and the threshold below which OCR is added.
#[derive(Clone, Copy, Debug)]
pub struct ExtractConfig {
    /// Query AT-SPI (only meaningful when the screenshot is the real desktop).
    pub atspi: bool,
    /// Add OCR boxes when AT-SPI gave fewer elements than this.
    pub ocr_below: usize,
}

/// Extracts and merges candidates. `image` is the (possibly downscaled) frame, of size
/// `sent`, for OCR; boxes are returned in `screen` pixels.
pub async fn extract<O: Ocr>(
    cfg: ExtractConfig,
    ocr: Option<&O>,
    image: &[u8],
    sent: (u32, u32),
    screen: (u32, u32),
) -> Vec<Candidate> {
    let mut lists = Vec::new();
    let mut atspi_count = 0;
    if cfg.atspi
        && let Ok(list) = extract_atspi(screen).await
    {
        atspi_count = list.len();
        lists.push(list);
    }
    if atspi_count < cfg.ocr_below
        && let Some(ocr) = ocr
        && let Ok(mut list) = ocr.boxes(image).await
    {
        scale_elements(&mut list, sent, screen);
        lists.push(list);
    }
    merge(lists, MAX_CANDIDATES)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn el(role: &str, name: &str, bbox: [f64; 4], source: Source) -> RawElement {
        RawElement {
            role: role.into(),
            name: name.into(),
            bbox,
            source,
        }
    }

    fn geometry(scale: f64) -> Geometry {
        let window = json!({"at":[100,50],"size":[800,600],"monitor":1,"pid":1,"title":"t"});
        let monitors = json!([
            {"id":0,"x":0,"y":0,"width":1920,"height":1080,"scale":1.0},
            {"id":1,"x":0,"y":0,"width":(1920.0*scale) as i64,"height":(1080.0*scale) as i64,"scale":scale}
        ]);
        Geometry::from_hyprctl(&window, &monitors).unwrap()
    }

    const FIXTURE: &str = r#"{"elements":[
      {"role":"push button","name":"Save","x":10,"y":20,"w":60,"h":30,"showing":true,"visible":true},
      {"role":"push button","name":"Hidden","x":10,"y":60,"w":60,"h":30,"showing":false,"visible":true},
      {"role":"menu item","name":"  File\n","x":0,"y":0,"w":40,"h":20,"showing":true,"visible":true},
      {"role":"text","name":"","x":100,"y":100,"w":0,"h":10,"showing":true,"visible":true},
      {"role":"link","name":"Offscreen","x":900,"y":10,"w":50,"h":20,"showing":true,"visible":true},
      {"role":"icon","name":"Unlaid","x":0,"y":0,"w":1,"h":1,"showing":true,"visible":true},
      {"role":"check box","name":"Wide","x":780,"y":300,"w":100,"h":20,"showing":true,"visible":true}
    ]}"#;

    #[test]
    fn parses_atspi_fixture_and_filters() {
        let g = geometry(1.0);
        let out = parse_atspi(FIXTURE, &g, (1920, 1080)).unwrap();
        let names: Vec<_> = out.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["Save", "File", "Wide"]);
        // Window origin (100, 50) is added.
        assert_eq!(out[0].bbox, [110.0, 70.0, 170.0, 100.0]);
        // The wide box is clipped to the window's right edge (800).
        assert_eq!(out[2].bbox, [880.0, 350.0, 900.0, 370.0]);
        assert!(parse_atspi("not json", &g, (1920, 1080)).is_err());
    }

    #[test]
    fn monitor_scale_maps_to_screenshot_pixels() {
        // A 2x monitor: logical 960x540, screenshot is the 1920x1080 physical size.
        let g = geometry(2.0);
        assert_eq!(g.monitor_size, (1920.0, 1080.0));
        let g = Geometry {
            monitor_size: (960.0, 540.0),
            ..g
        };
        let b = g.to_screenshot([10.0, 20.0, 30.0, 40.0], (1920, 1080));
        assert_eq!(b, [220.0, 140.0, 260.0, 180.0]);
        // Screenshot downscaled to 1280x720 as well.
        let b = g.to_screenshot([10.0, 20.0, 30.0, 40.0], (1280, 720));
        let want = [
            110.0 * 4.0 / 3.0,
            70.0 * 4.0 / 3.0,
            130.0 * 4.0 / 3.0,
            90.0 * 4.0 / 3.0,
        ];
        assert!(
            b.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-9),
            "{b:?}"
        );
    }

    #[test]
    fn rotated_monitor_swaps_dimensions() {
        let window = json!({"at":[0,0],"size":[10,10],"monitor":0});
        let monitors =
            json!([{"id":0,"x":0,"y":0,"width":1080,"height":1920,"scale":1.0,"transform":1}]);
        let g = Geometry::from_hyprctl(&window, &monitors).unwrap();
        assert_eq!(g.monitor_size, (1920.0, 1080.0));
        assert!(
            Geometry::from_hyprctl(&json!({"at":[0,0],"size":[1,1],"monitor":7}), &monitors)
                .is_err()
        );
    }

    #[test]
    fn labels_run_a_to_z_then_a_to_z() {
        assert_eq!(label_for(0), Some('A'));
        assert_eq!(label_for(25), Some('Z'));
        assert_eq!(label_for(26), Some('a'));
        assert_eq!(label_for(51), Some('z'));
        assert_eq!(label_for(52), None);
    }

    #[test]
    fn merge_dedupes_orders_and_labels() {
        let atspi = vec![
            el(
                "push button",
                "Save",
                [100.0, 10.0, 160.0, 40.0],
                Source::Atspi,
            ),
            el("menu item", "File", [0.0, 0.0, 40.0, 20.0], Source::Atspi),
        ];
        let ocr = vec![
            // Same element as Save: dropped by IoU.
            el("text", "Save", [102.0, 12.0, 158.0, 38.0], Source::Ocr),
            // Text inside the File menu item whose name contains it: dropped.
            el("text", "Fil", [5.0, 5.0, 20.0, 15.0], Source::Ocr),
            el("text", "Hello", [0.0, 200.0, 80.0, 220.0], Source::Ocr),
            // Tiny noise.
            el("text", "x", [0.0, 0.0, 1.0, 1.0], Source::Ocr),
        ];
        let c = merge(vec![atspi.clone(), ocr.clone()], 52);
        let got: Vec<_> = c.iter().map(|c| (c.label, c.name.as_str())).collect();
        assert_eq!(got, [('A', "File"), ('B', "Save"), ('C', "Hello")]);
        // Deterministic regardless of input order.
        assert_eq!(c, merge(vec![ocr, atspi], 52));
        assert_eq!(c[0].centre(), (20.0, 10.0));
        assert_eq!(c[1].description(), "push button: Save");
    }

    #[test]
    fn merge_caps_at_fifty_two() {
        let many: Vec<_> = (0..80)
            .map(|i| {
                el(
                    "push button",
                    &format!("b{i}"),
                    [i as f64 * 20.0, 0.0, i as f64 * 20.0 + 15.0, 15.0],
                    Source::Atspi,
                )
            })
            .collect();
        let c = merge(vec![many], 100);
        assert_eq!(c.len(), 52);
        assert_eq!(c.last().unwrap().label, 'z');
    }

    #[test]
    fn tesseract_words_group_into_phrases() {
        let header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n";
        let rows = [
            "5\t1\t1\t1\t1\t1\t10\t10\t40\t20\t95\tFile",
            "5\t1\t1\t1\t1\t2\t60\t10\t40\t20\t95\tEdit",
            "5\t1\t1\t1\t1\t3\t300\t10\t50\t20\t92\tHelp",
            "5\t1\t1\t1\t2\t1\t10\t100\t30\t20\t20\tnoise",
            "4\t1\t1\t1\t1\t0\t0\t0\t0\t0\t-1\t",
        ];
        let tsv = format!("{header}{}\n", rows.join("\n"));
        let out = parse_tesseract_tsv(&tsv);
        let got: Vec<_> = out.iter().map(|e| (e.name.as_str(), e.bbox)).collect();
        assert_eq!(
            got,
            [
                ("File Edit", [10.0, 10.0, 100.0, 30.0]),
                ("Help", [300.0, 10.0, 350.0, 30.0])
            ]
        );
    }

    struct Fake(Vec<RawElement>);
    impl Ocr for Fake {
        async fn boxes(&self, _: &[u8]) -> Result<Vec<RawElement>> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn ocr_boxes_are_scaled_to_the_screen() {
        let ocr = Fake(vec![el(
            "text",
            "OK",
            [10.0, 10.0, 50.0, 30.0],
            Source::Ocr,
        )]);
        let cfg = ExtractConfig {
            atspi: false,
            ocr_below: 5,
        };
        let c = extract(cfg, Some(&ocr), b"", (1280, 720), (2560, 1440)).await;
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].bbox, [20.0, 20.0, 100.0, 60.0]);
        let none = extract::<Fake>(cfg, None, b"", (1280, 720), (1280, 720)).await;
        assert!(none.is_empty());
    }
}
