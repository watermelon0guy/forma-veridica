//! Пользовательские настройки приложения (`state.yaml`):
//! выбранная тема оформления, состояние боковой панели, недавние проекты
//! и состояние автопроверки обновлений.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use lib_ui::theme::{AccentPreset, ThemeMode};
use serde::{Deserialize, Serialize};

const MAX_RECENT_PROJECTS: usize = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPrefs {
    pub theme: ThemeMode,
    pub accent: AccentPreset,
    pub inspector_open: bool,
    pub recent_projects: Vec<PathBuf>,
    pub update_last_checked_unix: Option<u64>,
    pub update_skipped_version: Option<String>,
}

impl Default for UserPrefs {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            accent: AccentPreset::default(),
            inspector_open: true,
            recent_projects: Vec::new(),
            update_last_checked_unix: None,
            update_skipped_version: None,
        }
    }
}

fn non_empty_path(val: Option<&str>) -> Option<PathBuf> {
    val.filter(|s| !s.trim().is_empty()).map(PathBuf::from)
}

fn is_absolute_for_platform(path: &str, is_windows: bool) -> bool {
    if Path::new(path).is_absolute() {
        return true;
    }
    if is_windows {
        // На Unix `Path::is_absolute` не распознаёт Windows-пути вида `C:\...` или `\\server\...`.
        let bytes = path.as_bytes();
        let has_drive = bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'\\' | b'/');
        let is_unc = path.starts_with(r"\\") || path.starts_with("//");
        return has_drive || is_unc;
    }
    false
}

/// Определяет путь к файлу `state.yaml` по переменным окружения и платформе.
fn resolve_state_path(
    xdg: Option<&str>,
    appdata: Option<&str>,
    userprofile: Option<&str>,
    home: Option<&str>,
    is_windows: bool,
) -> Option<PathBuf> {
    // По спецификации XDG Base Directory относительный `XDG_CONFIG_HOME` должен игнорироваться.
    if let Some(raw_xdg) = xdg.filter(|s| !s.trim().is_empty())
        && is_absolute_for_platform(raw_xdg, is_windows)
    {
        return Some(
            PathBuf::from(raw_xdg)
                .join("forma-veridica")
                .join("state.yaml"),
        );
    }
    if is_windows {
        if let Some(dir) = non_empty_path(appdata) {
            return Some(dir.join("forma-veridica").join("state.yaml"));
        }
        if let Some(dir) = non_empty_path(userprofile) {
            return Some(
                dir.join(".config")
                    .join("forma-veridica")
                    .join("state.yaml"),
            );
        }
    }
    non_empty_path(home).map(|dir| {
        dir.join(".config")
            .join("forma-veridica")
            .join("state.yaml")
    })
}

/// Атомарно перезаписывает файл настроек через временный файл в том же каталоге.
fn write_file_atomically(path: &Path, content: &str) -> std::io::Result<()> {
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("state.yaml");
    let tmp = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));

    if let Err(err) = std::fs::write(&tmp, content) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }

    #[cfg(windows)]
    {
        // Под Windows `std::fs::rename` использует `MoveFileExW(MOVEFILE_REPLACE_EXISTING)`,
        // но может кратковременно отказывать из-за блокировки антивирусом или индексатором.
        // Делаем короткую серию повторов без удаления существующего `state.yaml`.
        for delay_ms in [15u64, 30, 45, 60, 75] {
            match std::fs::rename(&tmp, path) {
                Ok(()) => return Ok(()),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(delay_ms)),
            }
        }
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(())
    }
}

impl UserPrefs {
    fn state_path() -> Option<PathBuf> {
        let xdg = std::env::var("XDG_CONFIG_HOME").ok();
        #[cfg(windows)]
        let appdata = std::env::var("APPDATA").ok();
        #[cfg(not(windows))]
        let appdata: Option<String> = None;
        #[cfg(windows)]
        let userprofile = std::env::var("USERPROFILE").ok();
        #[cfg(not(windows))]
        let userprofile: Option<String> = None;
        let home = std::env::var("HOME").ok();

        resolve_state_path(
            xdg.as_deref(),
            appdata.as_deref(),
            userprofile.as_deref(),
            home.as_deref(),
            cfg!(windows),
        )
    }

    pub fn load() -> Self {
        let Some(path) = Self::state_path() else {
            return Self::default();
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let mut prefs: Self = serde_yml::from_str(&text).unwrap_or_default();
        // Удаляем из недавних проектов папки, которые больше не существуют.
        prefs.recent_projects.retain(|dir| dir.is_dir());
        prefs
    }

    pub fn save(&self) {
        let Some(path) = Self::state_path() else {
            return;
        };
        match serde_yml::to_string(self) {
            Ok(yaml) => {
                if let Err(e) = write_file_atomically(&path, &yaml) {
                    log::warn!("Не удалось сохранить настройки: {e}");
                }
            }
            Err(e) => {
                log::warn!("Не удалось сериализовать настройки: {e}");
            }
        }
    }

    pub fn push_recent_project(&mut self, dir: &Path) {
        let normalized = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        self.recent_projects.retain(|p| p != &normalized);
        self.recent_projects.insert(0, normalized);
        self.recent_projects.truncate(MAX_RECENT_PROJECTS);
        self.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_prefs_yaml_without_accent_and_update_fields_uses_defaults() {
        let yaml = "theme: light\ninspector_open: false\nrecent_projects: []\n";
        let parsed: UserPrefs = serde_yml::from_str(yaml).expect("parse legacy prefs");
        assert_eq!(parsed.theme, ThemeMode::Light);
        assert_eq!(parsed.accent, AccentPreset::Brass);
        assert!(!parsed.inspector_open);
        assert_eq!(parsed.update_last_checked_unix, None);
        assert_eq!(parsed.update_skipped_version, None);
    }

    #[test]
    fn prefs_yaml_roundtrips_accent_and_update_fields() {
        let prefs = UserPrefs {
            theme: ThemeMode::Dark,
            accent: AccentPreset::Petrol,
            inspector_open: true,
            recent_projects: Vec::new(),
            update_last_checked_unix: Some(1_735_400_000),
            update_skipped_version: Some("0.3.1".to_owned()),
        };
        let yaml = serde_yml::to_string(&prefs).expect("serialize prefs");
        let back: UserPrefs = serde_yml::from_str(&yaml).expect("deserialize prefs");
        assert_eq!(back.accent, AccentPreset::Petrol);
        assert_eq!(back.update_last_checked_unix, Some(1_735_400_000));
        assert_eq!(back.update_skipped_version.as_deref(), Some("0.3.1"));
    }

    #[test]
    fn resolve_state_path_linux_variants() {
        assert_eq!(
            resolve_state_path(
                Some("/xdg"),
                Some("C:\\AppData"),
                Some("C:\\User"),
                Some("/home/u"),
                false,
            ),
            Some(PathBuf::from("/xdg").join("forma-veridica").join("state.yaml"))
        );

        // На Linux APPDATA и USERPROFILE игнорируются, используется HOME.
        assert_eq!(
            resolve_state_path(
                Some("   "),
                Some("C:\\AppData"),
                Some("C:\\User"),
                Some("/home/u"),
                false,
            ),
            Some(
                PathBuf::from("/home/u")
                    .join(".config")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Относительный XDG_CONFIG_HOME игнорируется и падает в HOME (m9).
        assert_eq!(
            resolve_state_path(Some("relative/xdg"), None, None, Some("/home/u"), false),
            Some(
                PathBuf::from("/home/u")
                    .join(".config")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Если ни XDG_CONFIG_HOME, ни HOME не заданы на Linux, возвращается None.
        assert_eq!(
            resolve_state_path(None, Some("C:\\AppData"), Some("C:\\User"), Some(""), false),
            None
        );
    }

    #[test]
    fn resolve_state_path_windows_variants() {
        // Приоритет 1: XDG_CONFIG_HOME (только абсолютный путь).
        assert_eq!(
            resolve_state_path(
                Some("D:/xdg"),
                Some("C:/Users/u/AppData/Roaming"),
                Some("C:/Users/u"),
                Some("/home/u"),
                true,
            ),
            Some(
                PathBuf::from("D:/xdg")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Относительный XDG_CONFIG_HOME на Windows игнорируется и падает в APPDATA (m9).
        assert_eq!(
            resolve_state_path(
                Some("relative/xdg"),
                Some("C:/Users/u/AppData/Roaming"),
                Some("C:/Users/u"),
                Some("/home/u"),
                true,
            ),
            Some(
                PathBuf::from("C:/Users/u/AppData/Roaming")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Приоритет 2: APPDATA (при пустом XDG_CONFIG_HOME).
        assert_eq!(
            resolve_state_path(
                Some("  "),
                Some("C:/Users/u/AppData/Roaming"),
                Some("C:/Users/u"),
                Some("/home/u"),
                true,
            ),
            Some(
                PathBuf::from("C:/Users/u/AppData/Roaming")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Приоритет 3: USERPROFILE/.config (при пустых XDG и APPDATA).
        assert_eq!(
            resolve_state_path(None, Some(""), Some("C:/Users/u"), Some("/home/u"), true),
            Some(
                PathBuf::from("C:/Users/u")
                    .join(".config")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Приоритет 4: HOME/.config.
        assert_eq!(
            resolve_state_path(None, None, Some("   "), Some("C:/msys/home/u"), true),
            Some(
                PathBuf::from("C:/msys/home/u")
                    .join(".config")
                    .join("forma-veridica")
                    .join("state.yaml")
            )
        );

        // Все переменные пусты -> None.
        assert_eq!(
            resolve_state_path(Some(""), Some(" "), None, Some(""), true),
            None
        );
    }

    #[test]
    fn write_file_atomically_overwrites_existing_without_leaving_temp_files() {
        let dir = std::env::temp_dir().join(format!(
            "forma_veridica_prefs_atomic_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("state.yaml");

        write_file_atomically(&path, "theme: dark\n").expect("first write");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theme: dark\n");

        write_file_atomically(&path, "theme: light\n").expect("overwrite");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "theme: light\n");

        let entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 1, "не должно оставаться временных файлов");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
