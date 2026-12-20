//! Манифест проекта эксперимента (`project.yaml`).
//!
//! Папка проекта объединяет пути ко всем артефактам эксперимента: конфигу
//! калибровки, готовой калибровке, конфигу реконструкции (вместе с ROI) и
//! папке облаков точек. Пути внутри папки проекта хранятся относительными,
//! чтобы каталог можно было свободно переносить.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{CalibrationConfig, ReconstructionConfig};

/// Имя файла манифеста в корне папки проекта.
pub const PROJECT_MANIFEST_FILE: &str = "project.yaml";

fn default_schema_version() -> u32 {
    1
}

/// Сериализуемое описание проекта эксперимента.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_config: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_result: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruction_config: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_tab: Option<String>,
}

/// Открытый проект эксперимента, привязанный к каталогу на диске.
#[derive(Debug, Clone)]
pub struct Project {
    pub root_dir: PathBuf,
    pub manifest: ProjectManifest,
}

impl Project {
    /// Проверяет, содержит ли папка `project.yaml`.
    pub fn is_project_dir(dir: &Path) -> bool {
        dir.join(PROJECT_MANIFEST_FILE).is_file()
    }

    /// Путь к файлу `project.yaml`.
    pub fn manifest_path(&self) -> PathBuf {
        self.root_dir.join(PROJECT_MANIFEST_FILE)
    }

    /// Открывает существующий проект по пути к папке проекта или к файлу `project.yaml`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let (root_dir, manifest_path) = if path.is_dir() {
            (path.to_path_buf(), path.join(PROJECT_MANIFEST_FILE))
        } else {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            (parent.to_path_buf(), path.to_path_buf())
        };

        let text = std::fs::read_to_string(&manifest_path).map_err(|e| {
            format!(
                "Не удалось прочитать манифест проекта {}: {e}",
                manifest_path.display()
            )
        })?;
        let manifest: ProjectManifest = serde_yml::from_str(&text).map_err(|e| {
            format!(
                "Некорректный YAML манифеста проекта {}: {e}",
                manifest_path.display()
            )
        })?;
        validate_manifest_paths(&manifest)?;

        let root_dir = std::fs::canonicalize(&root_dir).unwrap_or(root_dir);
        Ok(Self { root_dir, manifest })
    }

    /// Создаёт новый проект в указанной папке (подхватывая стандартные файлы,
    /// если они уже там лежат) и сразу записывает `project.yaml`.
    pub fn create(root_dir: &Path, name: Option<String>) -> Result<Self, String> {
        std::fs::create_dir_all(root_dir).map_err(|e| {
            format!(
                "Не удалось создать папку проекта {}: {e}",
                root_dir.display()
            )
        })?;
        let root_dir = std::fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
        let project_name = name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                root_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("Эксперимент")
                    .to_owned()
            });

        let existing = |rel: &str| -> Option<PathBuf> {
            let p = PathBuf::from(rel);
            root_dir.join(&p).exists().then_some(p)
        };

        let calibration_config = existing("calibration_config.yaml");
        let calibration_result = existing("calibration.yaml");
        let reconstruction_config = existing("reconstruction_config.yaml");
        let output_dir = existing("clouds")
            .or_else(|| existing("point_clouds"))
            .or_else(|| has_ply_files(&root_dir).then(|| PathBuf::from(".")));

        let project = Self {
            root_dir,
            manifest: ProjectManifest {
                schema_version: default_schema_version(),
                name: project_name,
                notes: String::new(),
                calibration_config,
                calibration_result,
                reconstruction_config,
                output_dir,
                active_tab: None,
            },
        };
        project.save_manifest()?;
        Ok(project)
    }

    /// Создаёт абсолютно пустой новый проект в указанной папке (без автоподхвата
    /// существующих файлов и с отказом, если там уже лежит `project.yaml`).
    pub fn create_empty(root_dir: &Path, name: Option<String>) -> Result<Self, String> {
        if Self::is_project_dir(root_dir) {
            return Err(format!(
                "В папке {} уже существует {PROJECT_MANIFEST_FILE}",
                root_dir.display()
            ));
        }
        std::fs::create_dir_all(root_dir).map_err(|e| {
            format!(
                "Не удалось создать папку проекта {}: {e}",
                root_dir.display()
            )
        })?;
        let root_dir = std::fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
        let project_name = name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                root_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("Эксперимент")
                    .to_owned()
            });

        let project = Self {
            root_dir,
            manifest: ProjectManifest {
                schema_version: default_schema_version(),
                name: project_name,
                notes: String::new(),
                calibration_config: None,
                calibration_result: None,
                reconstruction_config: None,
                output_dir: Some(PathBuf::from("clouds")),
                active_tab: None,
            },
        };
        project.save_manifest()?;
        Ok(project)
    }

    /// Сохраняет `project.yaml` на диск.
    pub fn save_manifest(&self) -> Result<(), String> {
        validate_manifest_paths(&self.manifest)?;
        let yaml = serde_yml::to_string(&self.manifest)
            .map_err(|e| format!("Не удалось сериализовать манифест проекта: {e}"))?;
        let path = self.manifest_path();
        std::fs::write(&path, yaml).map_err(|e| {
            format!(
                "Не удалось сохранить манифест проекта {}: {e}",
                path.display()
            )
        })
    }

    /// Превращает относительный путь (от папки проекта) в абсолютный.
    pub fn resolve(&self, path: &Path) -> PathBuf {
        if path.as_os_str().is_empty() || path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root_dir.join(path)
        }
    }

    /// Делает путь относительным к папке проекта, если файл находится внутри неё.
    /// Внешние пути (например, общая папка видео) оставляет абсолютными и без `..`.
    pub fn relativize(&self, path: &Path) -> PathBuf {
        if path.as_os_str().is_empty() {
            return PathBuf::new();
        }
        let abs = if path.is_relative() {
            // Относительный путь без `..` уже валиден относительно папки проекта.
            if !path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return path.to_path_buf();
            }
            normalize_lexical(&self.root_dir.join(path))
        } else {
            normalize_lexical(path)
        };
        if let Ok(rel) = abs.strip_prefix(&self.root_dir) {
            return if rel.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                rel.to_path_buf()
            };
        }
        if let Ok(canon) = std::fs::canonicalize(&abs)
            && let Ok(rel) = canon.strip_prefix(&self.root_dir)
        {
            return if rel.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                rel.to_path_buf()
            };
        }
        abs
    }

    pub fn calibration_config_path(&self) -> PathBuf {
        match &self.manifest.calibration_config {
            Some(p) => self.resolve(p),
            None => self.root_dir.join("calibration_config.yaml"),
        }
    }

    pub fn calibration_result_path(&self) -> PathBuf {
        match &self.manifest.calibration_result {
            Some(p) => self.resolve(p),
            None => self.root_dir.join("calibration.yaml"),
        }
    }

    pub fn reconstruction_config_path(&self) -> PathBuf {
        match &self.manifest.reconstruction_config {
            Some(p) => self.resolve(p),
            None => self.root_dir.join("reconstruction_config.yaml"),
        }
    }

    pub fn output_dir_path(&self) -> PathBuf {
        match &self.manifest.output_dir {
            Some(p) => self.resolve(p),
            None => self.root_dir.join("clouds"),
        }
    }

    /// Резолвит относительные пути в загруженном конфиге калибровки от корня проекта.
    pub fn resolve_calibration_config(&self, cfg: &mut CalibrationConfig) {
        for cam in &mut cfg.cameras {
            cam.video_path = self.resolve(&cam.video_path);
        }
        if !cfg.output_path.as_os_str().is_empty() {
            cfg.output_path = self.resolve(&cfg.output_path);
        }
    }

    /// Копия конфига калибровки с путями внутри проекта, приведёнными к относительным.
    pub fn relativize_calibration_config(&self, cfg: &CalibrationConfig) -> CalibrationConfig {
        let mut out = cfg.clone();
        for cam in &mut out.cameras {
            cam.video_path = self.relativize(&cam.video_path);
        }
        if !out.output_path.as_os_str().is_empty() {
            out.output_path = self.relativize(&out.output_path);
        }
        out
    }

    /// Резолвит относительные пути в загруженном конфиге реконструкции от корня проекта.
    pub fn resolve_reconstruction_config(&self, cfg: &mut ReconstructionConfig) {
        for cam in &mut cfg.cameras {
            cam.video_path = self.resolve(&cam.video_path);
        }
        if !cfg.calibration_path.as_os_str().is_empty() {
            cfg.calibration_path = self.resolve(&cfg.calibration_path);
        }
        if !cfg.output_dir.as_os_str().is_empty() {
            cfg.output_dir = self.resolve(&cfg.output_dir);
        }
    }

    /// Копия конфига реконструкции с путями внутри проекта, приведёнными к относительным.
    pub fn relativize_reconstruction_config(
        &self,
        cfg: &ReconstructionConfig,
    ) -> ReconstructionConfig {
        let mut out = cfg.clone();
        for cam in &mut out.cameras {
            cam.video_path = self.relativize(&cam.video_path);
        }
        if !out.calibration_path.as_os_str().is_empty() {
            out.calibration_path = self.relativize(&out.calibration_path);
        }
        if !out.output_dir.as_os_str().is_empty() {
            out.output_dir = self.relativize(&out.output_dir);
        }
        out
    }
}

fn validate_manifest_paths(manifest: &ProjectManifest) -> Result<(), String> {
    for (field, opt) in [
        ("calibration_config", &manifest.calibration_config),
        ("calibration_result", &manifest.calibration_result),
        ("reconstruction_config", &manifest.reconstruction_config),
        ("output_dir", &manifest.output_dir),
    ] {
        if let Some(p) = opt
            && p.components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(format!(
                "Поле '{field}' в манифесте проекта не должно содержать '..': {}",
                p.display()
            ));
        }
    }
    Ok(())
}

/// Лексически сворачивает `.` и `..` в пути без обращения к файловой системе.
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let is_abs = path.is_absolute();
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !is_abs {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn has_ply_files(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .any(|entry| entry.path().extension().is_some_and(|ext| ext == "ply"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraConfig;

    #[test]
    fn project_create_open_and_relativize_roundtrip() {
        let base = std::env::temp_dir().join(format!(
            "fv_project_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("exp_demo");
        std::fs::create_dir_all(dir.join("clouds")).expect("create clouds");
        std::fs::write(dir.join("calibration.yaml"), "stub").expect("write calib");

        let mut project = Project::create(&dir, Some("Эксперимент 5".to_owned()))
            .expect("create project");
        assert!(Project::is_project_dir(&dir));
        assert_eq!(project.manifest.name, "Эксперимент 5");
        assert_eq!(
            project.manifest.calibration_result,
            Some(PathBuf::from("calibration.yaml"))
        );
        assert_eq!(project.manifest.output_dir, Some(PathBuf::from("clouds")));

        // Внутренний путь становится относительным, внешний остаётся абсолютным.
        let inner = project.root_dir.join("video").join("cam0.avi");
        assert_eq!(project.relativize(&inner), PathBuf::from("video/cam0.avi"));
        let external = PathBuf::from("/opt/shared/cam1.avi");
        assert_eq!(project.relativize(&external), external);

        // Резолв/релятивизация конфига реконструкции.
        let mut recon = ReconstructionConfig::default();
        recon.cameras.push(CameraConfig::new(&inner));
        recon.cameras.push(CameraConfig::new(&external));
        recon.calibration_path = project.root_dir.join("calibration.yaml");
        recon.output_dir = project.root_dir.join("clouds");

        let mut rel_cfg = project.relativize_reconstruction_config(&recon);
        assert_eq!(rel_cfg.cameras[0].video_path, PathBuf::from("video/cam0.avi"));
        assert_eq!(rel_cfg.cameras[1].video_path, external);
        assert_eq!(rel_cfg.calibration_path, PathBuf::from("calibration.yaml"));
        assert_eq!(rel_cfg.output_dir, PathBuf::from("clouds"));

        project.resolve_reconstruction_config(&mut rel_cfg);
        assert_eq!(rel_cfg.cameras[0].video_path, inner);
        assert_eq!(rel_cfg.calibration_path, project.root_dir.join("calibration.yaml"));

        project.manifest.notes = "Тестовая запись".to_owned();
        project.save_manifest().expect("save manifest");
        let reopened = Project::open(&dir).expect("reopen project");
        assert_eq!(reopened.manifest, project.manifest);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn create_empty_ignores_existing_files_and_rejects_duplicate_manifest() {
        let base = std::env::temp_dir().join(format!(
            "fv_project_empty_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("create dir");
        std::fs::write(base.join("calibration.yaml"), "stub").expect("write calib");

        let p = Project::create_empty(&base, Some("Чистый".to_owned())).expect("create_empty");
        assert!(p.manifest.calibration_config.is_none());
        assert!(p.manifest.calibration_result.is_none());
        assert!(p.manifest.reconstruction_config.is_none());

        let err = Project::create_empty(&base, None)
            .expect_err("повторное создание поверх project.yaml должно отклоняться");
        assert!(err.contains(PROJECT_MANIFEST_FILE));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn relativize_normalizes_parent_dir_and_manifest_roundtrips() {
        let base = std::env::temp_dir().join(format!(
            "fv_project_parent_dir_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("exp_a");
        let mut project = Project::create_empty(&dir, Some("Тест".to_owned())).expect("create");

        // Путь с `..`, выходящий за пределы корня, должен нормализоваться в абсолютный без `..`.
        let outside = project.root_dir.join("..").join("shared_clouds");
        let rel = project.relativize(&outside);
        assert!(rel.is_absolute());
        assert!(
            !rel.components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        );
        assert!(rel.ends_with("shared_clouds"));

        // Путь с `..`, возвращающийся внутрь корня, становится чистым относительным путём.
        let inside = project.root_dir.join("sub").join("..").join("clouds");
        assert_eq!(project.relativize(&inside), PathBuf::from("clouds"));

        project.manifest.output_dir = Some(rel);
        project.save_manifest().expect("save normalized manifest");
        Project::open(&dir).expect("reopen normalized manifest");

        let _ = std::fs::remove_dir_all(&base);
    }
}
