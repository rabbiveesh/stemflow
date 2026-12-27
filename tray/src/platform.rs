//! What only Windows has: the tray icon with its menu, the hotkeys, and where the panel
//! goes. Elsewhere these do nothing, so the panels can be tested there.

use crate::icon::Look;
use eframe::egui;

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub enum Event {
    /// The icon was pressed: its middle, in pixels.
    Icon(f64, f64),
    Hotkey(Key),
    Toggle,
    OpenLog,
    Quit,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub enum Key {
    Left,
    Right,
    Solo,
    NoBass,
    Running,
    Loop,
}

#[cfg(windows)]
mod win {
    use super::*;
    use global_hotkey::hotkey::{Code, HotKey, Modifiers};
    use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
    use std::sync::Arc;
    use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    use tray_icon::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
    use windows_sys::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS, POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    };

    use windows_sys::Win32::System::Threading::CreateMutexW;

    pub struct Platform {
        icon: TrayIcon,
        shown: Option<Look>,
        toggle: MenuItem,
        _keys: Option<GlobalHotKeyManager>,
        /// Hotkeys another program already has.
        pub taken: Vec<String>,
    }

    fn picture(look: Look) -> Option<tray_icon::Icon> {
        // Windows scales it down to what the taskbar's size needs
        let px = crate::icon::rgba(look, 64, egui::Color32::WHITE);
        tray_icon::Icon::from_rgba(px, 64, 64).ok()
    }

    impl Platform {
        /// On the thread that runs the windows. `on` is called from any thread.
        pub fn new(on: impl Fn(Event) + Send + Sync + Clone + 'static) -> Result<Self, String> {
            let menu = Menu::new();
            let toggle = MenuItem::new("Start stemflow", true, None);
            let log = MenuItem::new("Open log", true, None);
            let quit = MenuItem::new("Quit stemflow", true, None);
            menu.append_items(&[&toggle, &log, &PredefinedMenuItem::separator(), &quit])
                .map_err(|e| e.to_string())?;
            let ids = [
                (toggle.id().clone(), Event::Toggle),
                (log.id().clone(), Event::OpenLog),
                (quit.id().clone(), Event::Quit),
            ];
            let tell = on.clone();
            MenuEvent::set_event_handler(Some(Arc::new(move |e: MenuEvent| {
                if let Some((_, v)) = ids.iter().find(|(id, _)| *id == e.id) {
                    tell(*v);
                }
            })));
            let tell = on.clone();
            TrayIconEvent::set_event_handler(Some(move |e| {
                if let TrayIconEvent::Click {
                    rect,
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } = e
                {
                    let mid = |at: f64, size: u32| at + f64::from(size) / 2.0;
                    let (p, s) = (rect.position, rect.size);
                    tell(Event::Icon(mid(p.x, s.width), mid(p.y, s.height)));
                }
            }));
            let mut icon = TrayIconBuilder::new()
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(false)
                .with_tooltip("stemflow");
            if let Some(p) = picture(Look::Off) {
                icon = icon.with_icon(p);
            }
            let icon = icon.build().map_err(|e| e.to_string())?;

            // Ctrl+Alt, as ⌃⌥ on the Mac: Windows keeps most of Win+key for itself
            let mods = Modifiers::CONTROL | Modifiers::ALT;
            let keys = [
                ("Ctrl+Alt+[", mods, Code::BracketLeft, Key::Left),
                ("Ctrl+Alt+]", mods, Code::BracketRight, Key::Right),
                ("Ctrl+Alt+\\", mods, Code::Backslash, Key::Solo),
                (
                    "Ctrl+Alt+Shift+\\",
                    mods | Modifiers::SHIFT,
                    Code::Backslash,
                    Key::NoBass,
                ),
                ("Ctrl+Alt+B", mods, Code::KeyB, Key::Running),
                ("Ctrl+Alt+L", mods, Code::KeyL, Key::Loop),
            ];
            let manager = GlobalHotKeyManager::new().ok();
            let (mut have, mut taken) = (Vec::new(), Vec::new());
            for (name, m, code, key) in keys {
                let h = HotKey::new(Some(m), code);
                match manager.as_ref().map(|k| k.register(h)) {
                    Some(Ok(())) => have.push((h.id(), key)),
                    _ => taken.push(name.to_string()),
                }
            }
            GlobalHotKeyEvent::set_event_handler(Some(move |e: GlobalHotKeyEvent| {
                if e.state == HotKeyState::Pressed {
                    if let Some((_, k)) = have.iter().find(|(id, _)| *id == e.id) {
                        on(Event::Hotkey(*k));
                    }
                }
            }));
            Ok(Platform {
                icon,
                shown: None,
                toggle,
                _keys: manager,
                taken,
            })
        }

        pub fn look(&mut self, look: Look) {
            if self.shown == Some(look) {
                return;
            }
            self.shown = Some(look);
            let _ = self.icon.set_icon(picture(look));
            self.toggle.set_text(if look == Look::Off {
                "Start stemflow"
            } else {
                "Stop stemflow"
            });
            let _ = self.icon.set_tooltip(Some(match look {
                Look::Off => "stemflow: off",
                Look::Starting => "stemflow: starting",
                Look::On => "stemflow",
                Look::Behind => "stemflow: the model can't keep up",
            }));
        }
    }

    /// Whether this is the only one running, for as long as it runs.
    pub fn only_one() -> bool {
        let name: Vec<u16> = "stemflow-tray\0".encode_utf16().collect();
        // SAFETY: plain calls; `name` ends in a 0. The handle is kept until the app exits.
        unsafe {
            let h = CreateMutexW(std::ptr::null(), 0, name.as_ptr());
            h.is_null() || GetLastError() != ERROR_ALREADY_EXISTS
        }
    }

    /// The part of the screen at (x, y) the taskbar leaves free, in pixels.
    pub fn work_area(x: f64, y: f64) -> Option<egui::Rect> {
        let zero = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        let mut i = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            rcMonitor: zero,
            rcWork: zero,
            dwFlags: 0,
        };
        // SAFETY: plain calls; `i` is a MONITORINFO with its size set
        let ok = unsafe {
            let m = MonitorFromPoint(
                POINT {
                    x: x as i32,
                    y: y as i32,
                },
                MONITOR_DEFAULTTONEAREST,
            );
            GetMonitorInfoW(m, &mut i)
        };
        let w = i.rcWork;
        let at = |x, y| egui::pos2(x as f32, y as f32);
        (ok != 0).then(|| egui::Rect::from_min_max(at(w.left, w.top), at(w.right, w.bottom)))
    }
}

#[cfg(windows)]
pub use win::{only_one, work_area, Platform};

#[cfg(not(windows))]
pub struct Platform {
    pub taken: Vec<String>,
}

#[cfg(not(windows))]
impl Platform {
    /// There's no icon to press here: the panel just opens.
    pub fn new(on: impl Fn(Event) + Send + Sync + Clone + 'static) -> Result<Self, String> {
        on(Event::Icon(0.0, 0.0));
        Ok(Platform { taken: Vec::new() })
    }
    pub fn look(&mut self, _: Look) {}
}

#[cfg(not(windows))]
pub fn only_one() -> bool {
    true
}

#[cfg(not(windows))]
pub fn work_area(_: f64, _: f64) -> Option<egui::Rect> {
    None
}

/// Where a panel of `size` goes for an icon at `icon`: over (or under) it, inside `area`.
/// All in pixels.
pub fn beside(icon: egui::Pos2, size: egui::Vec2, area: egui::Rect, gap: f32) -> egui::Pos2 {
    let x = (icon.x - size.x / 2.0)
        .min(area.right() - size.x - gap)
        .max(area.left() + gap);
    let y = if icon.y > area.center().y {
        area.bottom() - size.y - gap
    } else {
        area.top() + gap
    };
    egui::pos2(x, y.max(area.top()))
}

/// Opens a file or folder with what Windows opens it with.
pub fn open(path: &std::path::Path) {
    let with = if cfg!(windows) {
        "explorer"
    } else {
        "xdg-open"
    };
    let _ = std::process::Command::new(with).arg(path).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_panel_stays_on_screen() {
        let area = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1920.0, 1040.0));
        let size = egui::vec2(340.0, 300.0);
        // the tray at the right of a taskbar at the bottom, then one at the top
        assert_eq!(
            beside(egui::pos2(1800.0, 1060.0), size, area, 8.0),
            egui::pos2(1572.0, 732.0)
        );
        let under = egui::Rect::from_min_max(egui::pos2(0.0, 40.0), egui::pos2(1920.0, 1080.0));
        assert_eq!(
            beside(egui::pos2(900.0, 20.0), size, under, 8.0),
            egui::pos2(730.0, 48.0)
        );
        // a second screen to the left
        let left = egui::Rect::from_min_max(egui::pos2(-1280.0, 0.0), egui::pos2(0.0, 680.0));
        assert_eq!(
            beside(egui::pos2(-1270.0, 700.0), size, left, 8.0),
            egui::pos2(-1272.0, 372.0)
        );
    }
}
