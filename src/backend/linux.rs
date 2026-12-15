use std::{
    collections::BTreeSet,
    process::Stdio,
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use enigo::{Axis, Coordinate, Direction, Enigo, Key as EnigoKey, Keyboard, Mouse, Settings};
use serde_json::{Value, json};
use tokio::{
    process::Child,
    time::{Instant, sleep, timeout},
};

#[cfg(target_os = "linux")]
use super::portal::PortalInput;
use super::{
    capture::{Compositor, Monitor},
    keys,
};

#[cfg(not(target_os = "linux"))]
pub struct PortalInput;

#[cfg(not(target_os = "linux"))]
impl PortalInput {
    pub async fn move_to(&mut self, _: Cursor, _: crate::protocol::Screen) -> Result<()> {
        bail!("Portal input is only supported on Linux")
    }
    pub async fn button(&mut self, _: u32, _: bool) -> Result<()> {
        bail!("Portal input is only supported on Linux")
    }
    pub async fn scroll(&mut self, _: i32, _: i32) -> Result<()> {
        bail!("Portal input is only supported on Linux")
    }
    pub async fn key_code(&mut self, _: u32, _: bool) -> Result<()> {
        bail!("Portal input is only supported on Linux")
    }
    pub async fn press_chord(&mut self, _: u32, _: &[u32]) -> Result<()> {
        bail!("Portal input is only supported on Linux")
    }
    pub async fn type_text(&mut self, _: &str) -> Result<()> {
        bail!("Portal input is only supported on Linux")
    }
    pub async fn release_all(&mut self) -> Result<()> {
        Ok(())
    }
}
use crate::{
    cursor::Cursor,
    options::{executable, ydotool_socket},
    process::{Worker, command, output, run},
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum InputBackend {
    Sway,
    Hyprland,
    Portal,
    X11Enigo,
    GenericWaylandYdotool,
    Unavailable,
}

pub(crate) fn select_input_backend(
    compositor: Compositor,
    has_portal: bool,
    has_ydotool: bool,
    has_ydotool_socket: bool,
) -> InputBackend {
    match compositor {
        Compositor::Sway => InputBackend::Sway,
        Compositor::Hyprland => InputBackend::Hyprland,
        Compositor::X11 => InputBackend::X11Enigo,
        Compositor::GnomeWayland | Compositor::KdeWayland => {
            if has_portal {
                InputBackend::Portal
            } else if has_ydotool && has_ydotool_socket {
                InputBackend::GenericWaylandYdotool
            } else {
                InputBackend::Unavailable
            }
        }
        Compositor::GenericWayland => {
            if has_portal {
                InputBackend::Portal
            } else if has_ydotool && has_ydotool_socket {
                InputBackend::GenericWaylandYdotool
            } else {
                InputBackend::Unavailable
            }
        }
        Compositor::Windows | Compositor::None => InputBackend::Unavailable,
    }
}

#[cfg(target_os = "linux")]
async fn dbus_call_unit(
    destination: &str,
    path: &str,
    interface: &str,
    method: &str,
) -> Result<()> {
    timeout(Duration::from_millis(1500), async {
        let conn = ashpd::zbus::Connection::session()
            .await
            .map_err(|e| anyhow!("D-Bus session connection failed: {e}"))?;
        conn.call_method(Some(destination), path, Some(interface), method, &())
            .await
            .map_err(|e| anyhow!("D-Bus {destination}.{method} failed: {e}"))?;
        Ok::<(), anyhow::Error>(())
    })
    .await
    .context("D-Bus call timed out")?
}

#[cfg(not(target_os = "linux"))]
async fn dbus_call_unit(_: &str, _: &str, _: &str, _: &str) -> Result<()> {
    bail!("D-Bus calls are only supported on Linux")
}

#[cfg(target_os = "linux")]
async fn dbus_call_bool(
    destination: &str,
    path: &str,
    interface: &str,
    method: &str,
    arg: bool,
) -> Result<()> {
    timeout(Duration::from_millis(1500), async {
        let conn = ashpd::zbus::Connection::session()
            .await
            .map_err(|e| anyhow!("D-Bus session connection failed: {e}"))?;
        conn.call_method(Some(destination), path, Some(interface), method, &(arg,))
            .await
            .map_err(|e| anyhow!("D-Bus {destination}.{method} failed: {e}"))?;
        Ok::<(), anyhow::Error>(())
    })
    .await
    .context("D-Bus call timed out")?
}

#[cfg(not(target_os = "linux"))]
async fn dbus_call_bool(_: &str, _: &str, _: &str, _: &str, _: bool) -> Result<()> {
    bail!("D-Bus calls are only supported on Linux")
}

pub struct Linux {
    monitor: Monitor,
    cursor: Cursor,
    devices: Option<Worker>,
    portal: Option<PortalInput>,
    enigo: Option<Arc<Mutex<Enigo>>>,
    launcher: Option<Child>,
    dms: bool,
    legacy_dispatch: bool,
    buttons: BTreeSet<String>,
    pub modifiers: Vec<String>,
    pending_keys: Vec<u32>,
    pending_enigo_keys: Vec<EnigoKey>,
}

impl Linux {
    #[cfg(any(test, not(target_os = "linux")))]
    pub fn new(monitor: Monitor) -> Self {
        Self::with_portal(monitor, None)
    }

    pub fn with_portal(monitor: Monitor, portal: Option<PortalInput>) -> Self {
        Self {
            cursor: Cursor::center(monitor.screen),
            monitor,
            devices: None,
            portal,
            enigo: None,
            launcher: None,
            dms: false,
            legacy_dispatch: false,
            buttons: BTreeSet::new(),
            modifiers: vec![],
            pending_keys: vec![],
            pending_enigo_keys: vec![],
        }
    }

    fn sway(&self) -> bool {
        self.monitor.compositor == Compositor::Sway
    }
    fn hyprland(&self) -> bool {
        self.monitor.compositor == Compositor::Hyprland
    }
    /// Pointer buttons and scrolling go through the freefall-wayland virtual pointer.
    fn virtual_pointer(&self) -> bool {
        self.sway() || self.hyprland()
    }
    fn gnome(&self) -> bool {
        self.monitor.compositor == Compositor::GnomeWayland
    }
    fn kde(&self) -> bool {
        self.monitor.compositor == Compositor::KdeWayland
    }
    fn x11(&self) -> bool {
        self.monitor.compositor == Compositor::X11
    }
    fn generic_wayland(&self) -> bool {
        matches!(
            self.monitor.compositor,
            Compositor::GenericWayland | Compositor::GnomeWayland | Compositor::KdeWayland
        )
    }

    fn input_backend(&self) -> InputBackend {
        select_input_backend(
            self.monitor.compositor,
            self.portal.is_some(),
            executable("ydotool").is_some(),
            ydotool_socket().is_some(),
        )
    }

    fn ydotool_available(&self) -> bool {
        self.input_backend() == InputBackend::GenericWaylandYdotool
    }

    fn generic_wayland_unavailable_error() -> anyhow::Error {
        anyhow!(
            "Wayland input on this compositor requires ydotool with a running ydotoold daemon \
             (start ydotoold or set YDOTOOL_SOCKET), or run under X11 (enigo), Sway, or Hyprland"
        )
    }

    async fn with_enigo<F>(&mut self, op: F) -> Result<()>
    where
        F: FnOnce(&mut Enigo) -> Result<()> + Send + 'static,
    {
        let enigo = if let Some(existing) = &self.enigo {
            existing.clone()
        } else {
            let created = timeout(
                Duration::from_secs(3),
                tokio::task::spawn_blocking(|| {
                    Enigo::new(&Settings::default())
                        .map_err(|e| anyhow!("Failed to initialize X11 input via enigo: {e}"))
                }),
            )
            .await
            .context("Initializing X11 input timed out")??;
            let shared = Arc::new(Mutex::new(created?));
            self.enigo = Some(shared.clone());
            shared
        };
        timeout(
            Duration::from_secs(3),
            tokio::task::spawn_blocking(move || {
                let mut guard = enigo
                    .lock()
                    .map_err(|_| anyhow!("X11 input lock poisoned"))?;
                op(&mut guard)
            }),
        )
        .await
        .context("X11 input timed out")??
    }

    async fn devices(&mut self) -> Result<&mut Worker> {
        if self.devices.is_none() {
            let mut worker = Worker::start("freefall-wayland")?;
            worker.expect("ready").await?;
            self.devices = Some(worker);
        }
        Ok(self.devices.as_mut().unwrap())
    }

    async fn dispatch(&mut self, expression: &str, legacy: &[&str]) -> Result<()> {
        if !self.legacy_dispatch && run("hyprctl", &["dispatch", expression]).await.is_ok() {
            return Ok(());
        }
        let mut args = vec!["dispatch"];
        args.extend_from_slice(legacy);
        run("hyprctl", &args).await?;
        self.legacy_dispatch = true;
        Ok(())
    }

    async fn ydotool(&self, args: &[&str]) -> Result<()> {
        ensure!(!self.sway(), "Global input is disabled for Sway");
        ensure!(
            self.monitor.compositor != Compositor::None,
            "No display server detected (set WAYLAND_DISPLAY or DISPLAY)"
        );
        if self.generic_wayland() && !self.ydotool_available() {
            return Err(Self::generic_wayland_unavailable_error());
        }
        let mut cmd = command("ydotool");
        if let Some(socket) = ydotool_socket() {
            cmd.env("YDOTOOL_SOCKET", socket);
        }
        output(cmd.args(args), Duration::from_secs(3)).await?;
        Ok(())
    }

    async fn move_to(&mut self, cursor: Cursor) -> Result<()> {
        let Cursor { x, y } = cursor;
        let (sx, sy) = self.monitor.position(cursor);
        if self.sway() {
            let screen = self.monitor.screen;
            self.devices()
                .await?
                .input(json!({"op":"move","x":x,"y":y,"width":screen.width,"height":screen.height}))
                .await?;
        } else if self.hyprland() {
            self.dispatch(
                &format!("hl.dsp.cursor.move({{x={sx},y={sy}}})"),
                &["movecursor", &sx.to_string(), &sy.to_string()],
            )
            .await?;
        } else if let Some(portal) = &mut self.portal {
            portal.move_to(cursor, self.monitor.screen).await?;
        } else if self.x11() {
            self.with_enigo(move |enigo| {
                enigo
                    .move_mouse(sx, sy, Coordinate::Abs)
                    .map_err(|e| anyhow!("X11 pointer move failed: {e}"))
            })
            .await?;
        } else {
            self.ydotool(&[
                "mousemove",
                "--absolute",
                "-x",
                &sx.to_string(),
                "-y",
                &sy.to_string(),
            ])
            .await?;
        }
        self.cursor = cursor;
        Ok(())
    }

    async fn button(&mut self, button: &str, down: bool) -> Result<()> {
        let code = keys::button(button)?;
        // Register before awaiting the process. Disconnect can interrupt either edge.
        if down {
            self.buttons.insert(button.to_owned());
        }
        let result = self.button_input(button, code, down).await;
        if down && result.is_err() {
            // The press never happened, so there is nothing to release later.
            self.buttons.remove(button);
        }
        result?;
        if !down {
            self.buttons.remove(button);
        }
        Ok(())
    }

    async fn button_input(&mut self, button: &str, code: u32, down: bool) -> Result<()> {
        if self.virtual_pointer() {
            self.devices()
                .await?
                .input(json!({"op":"button","code":code,"down":down}))
                .await?;
        } else if let Some(portal) = &mut self.portal {
            portal.button(code, down).await?;
        } else if self.x11() {
            let enigo_button = keys::enigo_button(button)?;
            let dir = if down {
                Direction::Press
            } else {
                Direction::Release
            };
            self.with_enigo(move |enigo| {
                enigo
                    .button(enigo_button, dir)
                    .map_err(|e| anyhow!("X11 mouse button failed: {e}"))
            })
            .await?;
        } else {
            let action = if down { 0x40 } else { 0x80 };
            self.ydotool(&["click", &format!("{:#x}", action + code - 272)])
                .await?;
        }
        Ok(())
    }

    async fn send_keys(&self, sequence: impl IntoIterator<Item = (u32, bool)>) -> Result<()> {
        let seq: Vec<_> = sequence
            .into_iter()
            .map(|(k, down)| format!("{k}:{}", u8::from(down)))
            .collect();
        if seq.is_empty() {
            return Ok(());
        }
        let mut args = vec!["key"];
        args.extend(seq.iter().map(String::as_str));
        self.ydotool(&args).await
    }

    async fn release_pending_keys(&mut self) -> Result<()> {
        if !self.pending_enigo_keys.is_empty() {
            let keys: Vec<EnigoKey> = self.pending_enigo_keys.drain(..).rev().collect();
            if self.enigo.is_some() {
                self.with_enigo(move |enigo| {
                    for key in keys {
                        enigo
                            .key(key, Direction::Release)
                            .map_err(|e| anyhow!("X11 key release failed: {e}"))?;
                    }
                    Ok(())
                })
                .await?;
            }
        }
        if !self.pending_keys.is_empty() {
            let keys: Vec<u32> = self.pending_keys.drain(..).rev().collect();
            if let Some(portal) = &mut self.portal {
                for code in keys {
                    portal.key_code(code, false).await?;
                }
            } else {
                self.send_keys(keys.into_iter().map(|k| (k, false))).await?;
            }
        }
        Ok(())
    }

    async fn start_pointer_modifiers(&mut self) -> Result<()> {
        if self.sway() || self.modifiers.is_empty() {
            return Ok(());
        }
        if let Some(portal) = &mut self.portal {
            let codes = keys::codes(&self.modifiers)?;
            self.pending_keys = codes.clone();
            for code in codes {
                portal.key_code(code, true).await?;
            }
            return Ok(());
        }
        if self.x11() {
            let mods: Vec<EnigoKey> = self
                .modifiers
                .iter()
                .map(|m| keys::enigo_modifier(m))
                .collect::<Result<_>>()?;
            self.pending_enigo_keys = mods.clone();
            self.with_enigo(move |enigo| {
                for key in mods {
                    enigo
                        .key(key, Direction::Press)
                        .map_err(|e| anyhow!("X11 modifier press failed: {e}"))?;
                }
                Ok(())
            })
            .await?;
        } else {
            self.pending_keys = keys::codes(&self.modifiers)?;
            self.send_keys(self.pending_keys.iter().map(|&k| (k, true)))
                .await?;
        }
        Ok(())
    }

    async fn press_x11(&mut self, key: &str, mods: &[String]) -> Result<()> {
        let mut enigo_mods: Vec<EnigoKey> = mods
            .iter()
            .map(|m| keys::enigo_modifier(m))
            .collect::<Result<_>>()?;
        if enigo_mods.is_empty() && key.chars().count() == 1 && !key.contains(['\n', '\r', '\t']) {
            return self.type_part(key).await;
        }
        let target =
            if !enigo_mods.is_empty() && key.len() == 1 && key.as_bytes()[0].is_ascii_uppercase() {
                if !enigo_mods.contains(&EnigoKey::Shift) && !enigo_mods.contains(&EnigoKey::RShift)
                {
                    enigo_mods.push(EnigoKey::Shift);
                }
                EnigoKey::Unicode(key.as_bytes()[0].to_ascii_lowercase() as char)
            } else {
                keys::enigo_key(key)?
            };
        self.pending_enigo_keys = enigo_mods.clone();
        self.with_enigo(move |enigo| {
            for &m in &enigo_mods {
                enigo
                    .key(m, Direction::Press)
                    .map_err(|e| anyhow!("X11 modifier press failed: {e}"))?;
            }
            let click_result = enigo
                .key(target, Direction::Click)
                .map_err(|e| anyhow!("X11 key press failed: {e}"));
            let mut release_err = None;
            for &m in enigo_mods.iter().rev() {
                if let Err(e) = enigo.key(m, Direction::Release)
                    && release_err.is_none()
                {
                    release_err = Some(anyhow!("X11 modifier release failed: {e}"));
                }
            }
            click_result?;
            if let Some(err) = release_err {
                return Err(err);
            }
            Ok(())
        })
        .await?;
        self.pending_enigo_keys.clear();
        Ok(())
    }

    async fn press(&mut self, key: &str, mods: &[String]) -> Result<()> {
        if self.x11() {
            return self.press_x11(key, mods).await;
        }
        if self.portal.is_some() {
            if mods.is_empty() && key.chars().count() == 1 && !key.contains(['\n', '\r', '\t']) {
                return self.type_part(key).await;
            }
            let mask = keys::mask(mods)?;
            if let Some((code, shifted)) = keys::key(key) {
                let mut mod_codes = keys::codes(mods)?;
                if shifted && mask & 1 == 0 {
                    mod_codes.push(42);
                }
                return self
                    .portal
                    .as_mut()
                    .unwrap()
                    .press_chord(code, &mod_codes)
                    .await;
            }
            if let Ok((_, code, _)) = keys::modifier(&key.to_ascii_lowercase()) {
                let mod_codes = keys::codes(mods)?;
                return self
                    .portal
                    .as_mut()
                    .unwrap()
                    .press_chord(code, &mod_codes)
                    .await;
            }
            bail!("Unsupported key for portal input: {key}");
        }
        ensure!(
            self.monitor.compositor != Compositor::None,
            "No display server detected (set WAYLAND_DISPLAY or DISPLAY)"
        );
        let lower = key.to_ascii_lowercase();
        if self.dms && matches!(lower.as_str(), "enter" | "return" | "escape" | "esc") {
            if matches!(lower.as_str(), "enter" | "return") {
                self.wait_for_launcher(true).await?;
            }
            self.dms = false;
        }
        let mask = keys::mask(mods)?;
        let super_chord = self.hyprland() && mask & keys::SUPER_MASK != 0;
        if let Some((code, shifted)) = keys::key(key) {
            // Hyprland matches physical shortcuts against its keymap. wtype
            // assigns temporary keycodes which can trigger a different binding.
            let ctrl_alt_fn = matches!(code, 59..=68 | 87 | 88) && mask & (4 | 8) == (4 | 8);
            if self.sway()
                || super_chord
                || self.hyprland() && (code == keys::KEY_LEFTMETA || ctrl_alt_fn)
            {
                return self
                    .devices()
                    .await?
                    .input(json!({"op":"press","code":code,"mods":mask|u32::from(shifted)}))
                    .await;
            }
            let can_ydotool = if self.generic_wayland() {
                self.ydotool_available()
            } else {
                executable("ydotool").is_some()
            };
            if (!mods.is_empty() || key.len() > 1 || key == " ") && can_ydotool {
                let mut codes = keys::codes(mods)?;
                if shifted && mask & 1 == 0 {
                    codes.push(42);
                }
                codes.push(code);
                self.pending_keys = codes;
                self.send_keys(
                    self.pending_keys
                        .iter()
                        .map(|&k| (k, true))
                        .chain(self.pending_keys.iter().rev().map(|&k| (k, false))),
                )
                .await?;
                self.pending_keys.clear();
                return Ok(());
            }
        }
        ensure!(!super_chord, "Unsupported key in Super shortcut: {key}");
        if mods.is_empty() && key.chars().count() == 1 && !key.contains(['\n', '\r', '\t']) {
            return self.type_part(key).await;
        }
        let name = keys::wtype_key(key);
        ensure!(!name.is_empty(), "Missing key name");
        let mut args = vec!["-s", "45"];
        for m in mods {
            args.extend(["-M", keys::modifier(m)?.0]);
        }
        args.extend(["-k", &name]);
        if self.generic_wayland() {
            if executable("wtype").is_some() && run("wtype", &args).await.is_ok() {
                return Ok(());
            }
            return Err(Self::generic_wayland_unavailable_error());
        }
        run("wtype", &args).await?;
        Ok(())
    }

    async fn type_part(&mut self, text: &str) -> Result<()> {
        if let Some(portal) = &mut self.portal {
            return portal.type_text(text).await;
        }
        if self.x11() {
            let owned = text.to_owned();
            return self
                .with_enigo(move |enigo| {
                    enigo
                        .text(&owned)
                        .map_err(|e| anyhow!("X11 text input failed: {e}"))
                })
                .await;
        }
        ensure!(
            self.monitor.compositor != Compositor::None,
            "No display server detected (set WAYLAND_DISPLAY or DISPLAY)"
        );
        if self.generic_wayland() {
            if executable("wtype").is_some()
                && run("wtype", &["-s", "45", "--", text]).await.is_ok()
            {
                return Ok(());
            }
            if self.ydotool_available() {
                return self
                    .ydotool(&["type", "--key-delay", "1", "--", text])
                    .await;
            }
            return Err(Self::generic_wayland_unavailable_error());
        }
        if self.sway() || executable("wtype").is_some() {
            run("wtype", &["-s", "45", "--", text]).await?;
        } else {
            self.ydotool(&["type", "--key-delay", "1", "--", text])
                .await?;
        }
        Ok(())
    }

    async fn type_text(&mut self, text: &str) -> Result<()> {
        ensure!(!text.contains('\0'), "Invalid text");
        if self.dms {
            self.wait_for_launcher(false).await?;
        }
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        for chunk in text.split_inclusive(['\n', '\t']) {
            let part = chunk.trim_end_matches(['\n', '\t']);
            if !part.is_empty() {
                self.type_part(part).await?;
            }
            if chunk.ends_with('\n') {
                self.press("enter", &[]).await?;
            }
            if chunk.ends_with('\t') {
                self.press("tab", &[]).await?;
            }
        }
        Ok(())
    }

    async fn wait_for_launcher(&self, require_match: bool) -> Result<()> {
        let deadline = Instant::now() + Duration::from_millis(1500);
        loop {
            let data = run("dms", &["ipc", "call", "island", "status"]).await?;
            let status: Value = serde_json::from_str(&data)?;
            if status.get("launcherInputFocused").is_none() {
                // Older DMS versions don't report focus.
                sleep(Duration::from_millis(180)).await;
                return Ok(());
            }
            if status["launcherInputFocused"] == true
                && (!require_match || status["launcherResultCount"].as_u64().unwrap_or(0) > 0)
            {
                return Ok(());
            }
            ensure!(Instant::now() < deadline, "No focused launcher result");
            sleep(Duration::from_millis(50)).await;
        }
    }

    async fn open_launcher(&mut self) -> Result<()> {
        if let Some(launcher) = &mut self.launcher
            && launcher.try_wait()?.is_none()
        {
            return Ok(());
        }
        if self.gnome() {
            if dbus_call_unit(
                "org.gnome.Shell",
                "/org/gnome/Shell",
                "org.gnome.Shell",
                "FocusSearch",
            )
            .await
            .is_ok()
            {
                sleep(Duration::from_millis(180)).await;
                return Ok(());
            }
            if self.portal.is_some() || self.ydotool_available() {
                self.press("super", &[]).await?;
                sleep(Duration::from_millis(220)).await;
                return Ok(());
            }
            bail!("Could not open GNOME Overview search")
        }
        if self.kde() {
            if dbus_call_unit("org.kde.krunner", "/App", "org.kde.krunner.App", "display")
                .await
                .is_ok()
            {
                sleep(Duration::from_millis(180)).await;
                return Ok(());
            }
            if self.portal.is_some() || self.ydotool_available() {
                self.press("space", &["alt".into()]).await?;
                sleep(Duration::from_millis(180)).await;
                return Ok(());
            }
            bail!("Could not open KDE KRunner")
        }
        if self.hyprland()
            && executable("dms").is_some()
            && run("dms", &["ipc", "call", "launcher", "open"])
                .await
                .is_ok()
        {
            self.dms = true;
            return self.wait_for_launcher(false).await;
        }
        let candidates: &[(&str, &[&str])] = if self.x11() {
            &[
                ("rofi", &["-show", "drun"]),
                (
                    "fuzzel",
                    &["--prompt=Open app: ", "--no-exit-on-keyboard-focus-loss"],
                ),
                ("dmenu_run", &[]),
                ("dmenu", &[]),
            ]
        } else {
            &[
                (
                    "fuzzel",
                    &["--prompt=Open app: ", "--no-exit-on-keyboard-focus-loss"],
                ),
                ("rofi", &["-show", "drun"]),
                ("wofi", &["--show", "drun"]),
            ]
        };
        for (program, args) in candidates {
            if executable(program).is_none() {
                continue;
            }
            let mut launcher = command(program).args(*args).stdout(Stdio::null()).spawn()?;
            if timeout(Duration::from_millis(200), launcher.wait())
                .await
                .is_err()
            {
                self.launcher = Some(launcher);
                return Ok(());
            }
        }
        if self.x11()
            || self.portal.is_some()
            || (self.generic_wayland() && self.ydotool_available())
        {
            return self.press("super", &[]).await;
        }
        bail!("No application launcher started")
    }

    async fn hotkey(&mut self, cmd: &Value) -> Result<()> {
        if let Some(name) = cmd["name"].as_str() {
            return match name.to_ascii_lowercase().as_str() {
                "spotlight" | "spotlight_window" => self.open_launcher().await,
                "show_desktop" if self.hyprland() => {
                    self.dispatch(
                        "hl.dsp.workspace.toggle_special()",
                        &["togglespecialworkspace"],
                    )
                    .await
                }
                "show_desktop" if self.gnome() => self.press("d", &["super".into()]).await,
                "show_desktop" if self.kde() => {
                    if dbus_call_bool("org.kde.KWin", "/KWin", "org.kde.KWin", "showDesktop", true)
                        .await
                        .is_ok()
                    {
                        return Ok(());
                    }
                    self.press("d", &["super".into()]).await
                }
                key @ ("space_left" | "space_right") if self.hyprland() => {
                    let target = if key == "space_left" { "e-1" } else { "e+1" };
                    self.dispatch(
                        &format!("hl.dsp.focus({{workspace=\"{target}\"}})"),
                        &["workspace", target],
                    )
                    .await
                }
                key @ ("space_left" | "space_right") if self.gnome() => {
                    let arrow = if key == "space_left" { "left" } else { "right" };
                    self.press(arrow, &["super".into(), "alt".into()]).await
                }
                key @ ("space_left" | "space_right") if self.kde() => {
                    let method = if key == "space_left" {
                        "previousDesktop"
                    } else {
                        "nextDesktop"
                    };
                    if dbus_call_unit("org.kde.KWin", "/KWin", "org.kde.KWin", method)
                        .await
                        .is_ok()
                    {
                        return Ok(());
                    }
                    let arrow = if key == "space_left" { "left" } else { "right" };
                    self.press(arrow, &["ctrl".into(), "super".into()]).await
                }
                _ => bail!("Unsupported hotkey: {name}"),
            };
        }
        let keys: Vec<String> = serde_json::from_value(cmd["keys"].clone())?;
        let (key, mods) = keys.split_last().context("Empty hotkey")?;
        self.press(key, mods).await
    }

    async fn drag(&mut self, cmd: &Value, button: &str) -> Result<()> {
        if let Some(start) = cmd.get("from") {
            self.move_to(self.cursor.target(start, self.monitor.screen)?)
                .await?;
        }
        let target = cmd.get("to").unwrap_or(cmd);
        if target.get("x").is_none() && target.get("y").is_none() {
            return self.button(button, true).await;
        }
        let start = self.cursor;
        let end = start.target(target, self.monitor.screen)?;
        self.button(button, true).await?;
        for i in 1..=8 {
            sleep(Duration::from_millis(15)).await;
            let interpolate = |x: u32, y: u32| (x * (8 - i) + y * i + 4) / 8;
            self.move_to(Cursor {
                x: interpolate(start.x, end.x),
                y: interpolate(start.y, end.y),
            })
            .await?;
        }
        self.button(button, false).await
    }

    async fn hold(&mut self, key: &str, down: bool) -> Result<()> {
        if keys::button(key).is_ok() {
            return self.button(key, down).await;
        }
        if !down && key.is_empty() {
            self.release_buttons().await;
            if let Some(portal) = &mut self.portal
                && let Err(e) = portal.release_all().await
            {
                eprintln!("[INPUT] Releasing portal input: {e:#}");
            }
            self.modifiers.clear();
        } else {
            let (_, code, _) = keys::modifier(key)?;
            self.modifiers
                .retain(|m| !keys::modifier(m).is_ok_and(|(_, held, _)| held == code));
            if down {
                self.modifiers.push(key.to_owned());
            }
        }
        if self.sway() {
            let mods = keys::mask(&self.modifiers)?;
            self.devices()
                .await?
                .input(json!({"op":"modifiers","mods":mods}))
                .await?;
        }
        Ok(())
    }

    async fn inspect(&self) -> String {
        let (w, h) = *self.monitor.dimensions.read().unwrap();
        let screen = self.monitor.screen;
        let mut description = format!("display={w}x{h}; stream={}x{}", screen.width, screen.height);
        if self.hyprland()
            && let Ok(data) = run("hyprctl", &["activewindow", "-j"]).await
            && let Ok(win) = serde_json::from_str::<Value>(&data)
        {
            description.push_str(&format!(
                "; active_class={}; active_title={}",
                win["class"], win["title"]
            ));
        }
        description
    }

    async fn action(&mut self, kind: &str, cmd: &Value) -> Result<()> {
        let button = cmd["button"].as_str().unwrap_or("left");
        match kind {
            "computer.move" => {
                self.move_to(self.cursor.target(cmd, self.monitor.screen)?)
                    .await?
            }
            "computer.click" => {
                let count = cmd
                    .get("count")
                    .or_else(|| cmd.get("clicks"))
                    .map_or(Some(1), Value::as_u64)
                    .context("Invalid click count")?;
                ensure!((1..=3).contains(&count), "Invalid click count");
                keys::button(button)?;
                self.dms = false;
                if cmd.get("x").is_some() || cmd.get("y").is_some() {
                    self.move_to(self.cursor.target(cmd, self.monitor.screen)?)
                        .await?;
                }
                self.start_pointer_modifiers().await?;
                for _ in 0..count {
                    self.button(button, true).await?;
                    self.button(button, false).await?;
                }
                self.release_pending_keys().await?;
            }
            "computer.drag" => self.drag(cmd, button).await?,
            "computer.scroll" => {
                let (dx, dy) = keys::scroll(cmd);
                if self.virtual_pointer() {
                    // A negative vertical service delta scrolls down, opposite to Wayland.
                    self.devices()
                        .await?
                        .input(json!({"op":"scroll","dx":-dx,"dy":-dy}))
                        .await?;
                } else if self.portal.is_some() {
                    self.start_pointer_modifiers().await?;
                    let scroll_result = self.portal.as_mut().unwrap().scroll(dx, dy).await;
                    let release_result = self.release_pending_keys().await;
                    scroll_result?;
                    release_result?;
                } else if self.x11() {
                    self.start_pointer_modifiers().await?;
                    let scroll_result = self
                        .with_enigo(move |enigo| {
                            if dy != 0 {
                                enigo
                                    .scroll(-dy, Axis::Vertical)
                                    .map_err(|e| anyhow!("X11 vertical scroll failed: {e}"))?;
                            }
                            if dx != 0 {
                                enigo
                                    .scroll(-dx, Axis::Horizontal)
                                    .map_err(|e| anyhow!("X11 horizontal scroll failed: {e}"))?;
                            }
                            Ok(())
                        })
                        .await;
                    let release_result = self.release_pending_keys().await;
                    scroll_result?;
                    release_result?;
                } else {
                    self.start_pointer_modifiers().await?;
                    self.ydotool(&["mousemove", "-w", "--", &dx.to_string(), &dy.to_string()])
                        .await?;
                    self.release_pending_keys().await?;
                }
            }
            "computer.hold" | "computer.release" => {
                let key = cmd["key"]
                    .as_str()
                    .or_else(|| cmd["button"].as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                self.hold(&key, kind == "computer.hold").await?;
            }
            "computer.press" => {
                let key = cmd["character"]
                    .as_str()
                    .or_else(|| cmd["key"].as_str())
                    .context("Missing key")?;
                self.press(key, &self.modifiers.clone()).await?;
            }
            "computer.hotkey" => self.hotkey(cmd).await?,
            "computer.text" => {
                self.type_text(cmd["text"].as_str().context("Missing text")?)
                    .await?
            }
            "computer.inspect" => println!("[COMMAND OUTPUT] {}", self.inspect().await),
            _ => bail!("Unsupported command: {kind}"),
        }
        Ok(())
    }

    pub async fn execute(&mut self, kind: &str, cmd: &Value) -> Result<()> {
        let result = self.action(kind, cmd).await;
        if result.is_err() {
            self.release_buttons().await;
            if let Err(e) = self.release_pending_keys().await {
                eprintln!("[INPUT] Releasing keys: {e:#}");
            }
        }
        result
    }

    async fn release_buttons(&mut self) {
        for button in self.buttons.clone() {
            if let Err(e) = self.button(&button, false).await {
                eprintln!("[INPUT] Releasing {button}: {e:#}");
                // Report a failed release once instead of on every later step.
                self.buttons.remove(&button);
            }
        }
    }

    pub async fn reset(&mut self) {
        self.release_buttons().await;
        if let Err(e) = self.release_pending_keys().await {
            eprintln!("[INPUT] Releasing keys: {e:#}");
        }
        if let Some(portal) = &mut self.portal
            && let Err(e) = portal.release_all().await
        {
            eprintln!("[INPUT] Releasing portal input: {e:#}");
        }
        self.modifiers.clear();
        self.dms = false;
        if let Some(enigo) = self.enigo.take() {
            let _ = tokio::task::spawn_blocking(move || drop(enigo)).await;
        }
        if let Some(mut worker) = self.devices.take() {
            drop(worker.writer.take());
            let _ = timeout(Duration::from_secs(1), worker.child.wait()).await;
        }
        if let Some(mut launcher) = self.launcher.take() {
            let _ = launcher.kill().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_backend_selection_preserves_sway_hyprland_x11_and_portal_wayland() {
        assert_eq!(
            select_input_backend(Compositor::Sway, false, true, true),
            InputBackend::Sway
        );
        assert_eq!(
            select_input_backend(Compositor::Sway, false, false, false),
            InputBackend::Sway
        );
        assert_eq!(
            select_input_backend(Compositor::Hyprland, false, true, true),
            InputBackend::Hyprland
        );
        assert_eq!(
            select_input_backend(Compositor::X11, false, false, false),
            InputBackend::X11Enigo
        );
        assert_eq!(
            select_input_backend(Compositor::GnomeWayland, true, false, false),
            InputBackend::Portal
        );
        assert_eq!(
            select_input_backend(Compositor::KdeWayland, true, false, false),
            InputBackend::Portal
        );
        assert_eq!(
            select_input_backend(Compositor::GnomeWayland, false, true, true),
            InputBackend::GenericWaylandYdotool
        );
        assert_eq!(
            select_input_backend(Compositor::KdeWayland, false, false, false),
            InputBackend::Unavailable
        );
        assert_eq!(
            select_input_backend(Compositor::GenericWayland, true, false, false),
            InputBackend::Portal
        );
        assert_eq!(
            select_input_backend(Compositor::GenericWayland, false, true, true),
            InputBackend::GenericWaylandYdotool
        );
        assert_eq!(
            select_input_backend(Compositor::GenericWayland, false, true, false),
            InputBackend::Unavailable
        );
        assert_eq!(
            select_input_backend(Compositor::GenericWayland, false, false, true),
            InputBackend::Unavailable
        );
        assert_eq!(
            select_input_backend(Compositor::None, true, true, true),
            InputBackend::Unavailable
        );
    }

    #[tokio::test]
    async fn sway_refuses_global_ydotool_and_x11_init_is_lazy() -> Result<()> {
        let sway = Linux::new(Monitor::default_for(Compositor::Sway));
        let err = sway.ydotool(&["click", "0x40"]).await.unwrap_err();
        assert!(err.to_string().contains("disabled for Sway"), "{err:#}");

        let none = Linux::new(Monitor::default_for(Compositor::None));
        let err = none.ydotool(&["click", "0x40"]).await.unwrap_err();
        assert!(
            err.to_string().contains("No display server detected"),
            "{err:#}"
        );

        let mut x11 = Linux::new(Monitor::default_for(Compositor::X11));
        assert_eq!(x11.input_backend(), InputBackend::X11Enigo);
        assert!(x11.enigo.is_none());
        x11.execute("computer.hold", &json!({"key": "ctrl"}))
            .await?;
        assert_eq!(x11.modifiers, ["ctrl"]);
        assert!(x11.enigo.is_none());
        x11.reset().await;
        assert!(x11.modifiers.is_empty());
        assert!(x11.buttons.is_empty());
        assert!(x11.pending_enigo_keys.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn release_touches_only_held_buttons() -> Result<()> {
        // No input backend exists here, so any release attempt would fail loudly.
        let mut linux = Linux::new(Monitor::default_for(Compositor::None));
        linux.execute("computer.release", &json!({})).await?;
        assert!(linux.buttons.is_empty());
        // A press that fails is never recorded as held.
        assert!(linux.button("left", true).await.is_err());
        assert!(linux.buttons.is_empty());
        linux.execute("computer.release", &json!({})).await?;
        // A held button whose release fails is reported once, then forgotten.
        linux.buttons.insert("left".into());
        linux.release_buttons().await;
        assert!(linux.buttons.is_empty());
        Ok(())
    }

    #[test]
    fn hyprland_uses_the_virtual_pointer() {
        assert!(Linux::new(Monitor::default_for(Compositor::Hyprland)).virtual_pointer());
        assert!(!Linux::new(Monitor::default_for(Compositor::X11)).virtual_pointer());
    }
}
