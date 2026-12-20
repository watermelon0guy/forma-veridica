//! Пользовательские настройки приложения (`~/.config/forma-veridica/state.yaml`):
//! выбранная тема оформления, состояние боковой панели и список недавних проектов.

use std::path::{Path, PathBuf};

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
}

impl Default for UserPrefs {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            accent: AccentPreset::default(),
            inspector_open: true,
            recent_projects: Vec::new(),
        }
    }
}

impl UserPrefs {
    fn state_path() -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return Some(PathBuf::from(xdg).join("forma-veridica").join("state.yaml"));
        }
        std::env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .map(|h| {
                PathBuf::from(h)
                    .join(".config")
                    .join("forma-veridica")
                    .join("state.yaml")
            })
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
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(yaml) = serde_yml::to_string(self) {
            // Атомарная запись через временный файл, чтобы не получить обрезанный YAML.
            let tmp = path.with_extension("yaml.tmp");
            if std::fs::write(&tmp, yaml).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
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
    fn legacy_prefs_yaml_without_accent_defaults_to_brass() {
        let yaml = "theme: light\ninspector_open: false\nrecent_projects: []\n";
        let parsed: UserPrefs = serde_yml::from_str(yaml).expect("parse legacy prefs");
        assert_eq!(parsed.theme, ThemeMode::Light);
        assert_eq!(parsed.accent, AccentPreset::Brass);
        assert!(!parsed.inspector_open);
    }

    #[test]
    fn prefs_yaml_roundtrips_accent_preset() {
        let prefs = UserPrefs {
            theme: ThemeMode::Dark,
            accent: AccentPreset::Petrol,
            inspector_open: true,
            recent_projects: Vec::new(),
        };
        let yaml = serde_yml::to_string(&prefs).expect("serialize prefs");
        let back: UserPrefs = serde_yml::from_str(&yaml).expect("deserialize prefs");
        assert_eq!(back.accent, AccentPreset::Petrol);
    }
}
