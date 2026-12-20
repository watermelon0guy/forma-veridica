//! `forma-veridica` — единое приложение для многокамерной калибровки,
//! 3D-реконструкции траекторий и анализа облаков точек.
//!
//! Режимы запуска:
//! - `forma-veridica [path]` — GUI (опционально открывает папку проекта, YAML или каталог PLY);
//! - `forma-veridica calibrate <config.yaml> <output.yaml>` — headless калибровка;
//! - `forma-veridica reconstruct <config.yaml> <output_dir>` — headless реконструкция;
//! - `forma-veridica view <dir> [options]` — GUI сразу на вкладке 3D-просмотра.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

use clap::{Parser, Subcommand};
use lib_cv::calibration::{load_calibration_bundle, save_calibration_bundle};
use lib_pipeline::config::{CalibrationConfig, ReconstructionConfig};
use lib_pipeline::runner::{
    ProgressUpdate, run_calibration_with_cancel, run_reconstruction_with_cancel,
};

mod ply;
mod prefs;
mod studio;
mod tabs;

use studio::{StartupAction, StudioApp};
use tabs::viewer::ViewerLaunchOptions;

#[derive(Parser)]
#[command(
    name = "forma-veridica",
    version,
    about = "Многокамерная калибровка, 3D-реконструкция и просмотр облаков точек"
)]
struct Cli {
    /// Необязательный путь для открытия в GUI: папка проекта, YAML или каталог frame_*.ply
    path: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Headless-запуск калибровки по YAML-конфигу
    Calibrate {
        /// Путь к YAML-конфигу калибровки
        config_path: PathBuf,
        /// Путь сохранения результата калибровки (YAML)
        output_path: PathBuf,
    },
    /// Headless-запуск 3D-реконструкции по YAML-конфигу
    Reconstruct {
        /// Путь к YAML-конфигу реконструкции
        config_path: PathBuf,
        /// Папка для сохранения облаков точек, tracks.csv и summary.yaml
        output_dir: PathBuf,
    },
    /// Открыть GUI сразу на вкладке 3D-просмотра облаков точек
    View {
        /// Каталог с frame_*.ply
        dir: Option<PathBuf>,
        /// Скорость проигрывания, кадров/с
        #[arg(long, default_value_t = 30.0)]
        fps: f32,
        /// С какого кадра начать (с нуля)
        #[arg(long, default_value_t = 0)]
        start: usize,
        /// Видео камеры 0 для наложения / PiP
        #[arg(long)]
        video: Option<PathBuf>,
        /// Калибровка (YAML) для точного наложения на кадр камеры
        #[arg(long)]
        calib: Option<PathBuf>,
        /// Сразу включить вид из камеры 0 с видео
        #[arg(long)]
        video_on: bool,
        /// Время первого облака в видео, с (если нет tracks.csv)
        #[arg(long, default_value_t = 0.0)]
        video_start: f64,
        /// Кадров видео на одно облако (если нет tracks.csv)
        #[arg(long, default_value_t = 1.0)]
        video_step: f64,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let is_gui = matches!(cli.command, None | Some(Commands::View { .. }));
    let default_log = if is_gui {
        "warn,forma_veridica=info,lib_pipeline=info,lib_cv=info"
    } else {
        "info"
    };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default_log)).init();

    let result: Result<(), Box<dyn std::error::Error>> = match cli.command {
        Some(Commands::Calibrate {
            config_path,
            output_path,
        }) => run_calibrate_cli(config_path, output_path),
        Some(Commands::Reconstruct {
            config_path,
            output_dir,
        }) => run_reconstruct_cli(config_path, output_dir),
        Some(Commands::View {
            dir,
            fps,
            start,
            video,
            calib,
            video_on,
            video_start,
            video_step,
        }) => run_gui(StartupAction {
            open_path: None,
            viewer: Some(ViewerLaunchOptions {
                dir,
                fps,
                start,
                video,
                calib,
                video_start,
                video_step,
                video_on,
            }),
        })
        .map_err(Into::into),
        None => run_gui(StartupAction {
            open_path: cli.path,
            viewer: None,
        })
        .map_err(Into::into),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run_calibrate_cli(
    config_path: PathBuf,
    output_path: PathBuf,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut config = CalibrationConfig::load_yaml_unchecked(&config_path)
        .map_err(|e| format!("Ошибка загрузки конфига: {e}"))?;
    validate_cli_output_path(&output_path)
        .map_err(|e| format!("Некорректный путь сохранения: {e}"))?;
    config.output_path = output_path;
    config
        .validate()
        .map_err(|e| format!("Некорректный конфиг калибровки: {e}"))?;

    let cancel = AtomicBool::new(false);
    let mut last_step = 0u8;
    let mut on_progress = |u: ProgressUpdate| {
        let step = (u.fraction * 10.0) as u8;
        if step > last_step {
            last_step = step;
            eprintln!("Прогресс: {}% — {}", step * 10, u.stage);
        }
    };

    let calibration = run_calibration_with_cancel(&config, &cancel, &mut on_progress)
        .map_err(|e| format!("Ошибка калибровки: {e}"))?;
    if let Some(quality) = &calibration.quality {
        println!("{}", quality.format_cli_summary());
    }
    save_calibration_bundle(&config.output_path, &calibration)
        .map_err(|e| format!("Ошибка сохранения калибровки: {e}"))?;
    println!(
        "Калибровка закончена и сохранена по пути:\n{}",
        config.output_path.display()
    );
    Ok(())
}

fn run_reconstruct_cli(
    config_path: PathBuf,
    output_dir: PathBuf,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut config = ReconstructionConfig::load_yaml_unchecked(&config_path)
        .map_err(|e| format!("Ошибка загрузки конфига: {e}"))?;

    if output_dir.is_file() {
        return Err(format!(
            "Указанный путь '{}' является файлом, а нужна папка",
            output_dir.display()
        )
        .into());
    }
    if !output_dir.exists() {
        std::fs::create_dir_all(&output_dir)
            .map_err(|e| format!("Не удалось создать папку '{}': {e}", output_dir.display()))?;
    }
    config.output_dir = output_dir;
    config
        .validate()
        .map_err(|e| format!("Некорректный конфиг реконструкции: {e}"))?;

    let calibration = load_calibration_bundle(&config.calibration_path)?;
    let cancel = AtomicBool::new(false);
    let mut last_step = 0u8;
    let mut on_progress = |u: ProgressUpdate| {
        let step = (u.fraction * 10.0) as u8;
        if step > last_step {
            last_step = step;
            eprintln!("Прогресс: {}% — {}", step * 10, u.stage);
        }
    };

    let summary = run_reconstruction_with_cancel(&config, &calibration, &cancel, &mut on_progress)
        .map_err(|e| format!("Ошибка реконструкции: {e}"))?;
    println!(
        "Реконструкция закончена ({} сэмплов, треков {} -> {}) и сохранена по пути:\n{}",
        summary.samples_processed,
        summary.initial_seeds,
        summary.final_live_tracks,
        config.output_dir.display()
    );
    Ok(())
}

/// N19: проверяет путь вывода до запуска калибровки, чтобы не потерять
/// результат после долгого прогона из-за отсутствующего каталога.
fn validate_cli_output_path(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("Путь сохранения калибровки не должен быть пустым".to_owned());
    }
    if path.is_dir() {
        return Err(format!(
            "Путь сохранения {} является каталогом",
            path.display()
        ));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.is_dir()
    {
        return Err(format!(
            "Каталог для сохранения {} не существует",
            parent.display()
        ));
    }
    Ok(())
}

fn run_gui(startup: StartupAction) -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Forma Veridica")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Forma Veridica",
        options,
        Box::new(move |cc| Ok(Box::new(StudioApp::new(&cc.egui_ctx, startup)))),
    )
}

#[cfg(test)]
mod tests {
    use super::{Cli, Commands, validate_cli_output_path};
    use clap::Parser;
    use lib_pipeline::config::ReconstructionConfig;
    use std::path::PathBuf;

    #[test]
    fn validate_cli_output_path_checks_parent_and_directory() {
        assert!(
            validate_cli_output_path(std::path::Path::new("")).is_err(),
            "пустой путь должен отклоняться"
        );
        let base = std::env::temp_dir().join(format!(
            "forma_veridica_n19_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&base).expect("временный каталог");

        let missing_parent: PathBuf = base.join("missing").join("calibration.yaml");
        assert!(
            validate_cli_output_path(&missing_parent).is_err(),
            "несуществующий родительский каталог должен отклоняться"
        );
        assert!(
            validate_cli_output_path(&base).is_err(),
            "путь-каталог должен отклоняться"
        );
        let valid_file = base.join("calibration.yaml");
        assert!(
            validate_cli_output_path(&valid_file).is_ok(),
            "валидный файл в существующем каталоге должен приниматься"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn cli_parses_subcommands_and_startup_path() {
        let cal = Cli::try_parse_from(["forma-veridica", "calibrate", "c.yaml", "out.yaml"])
            .expect("parse calibrate");
        assert!(matches!(cal.command, Some(Commands::Calibrate { .. })));

        let rec = Cli::try_parse_from(["forma-veridica", "reconstruct", "r.yaml", "/tmp/out"])
            .expect("parse reconstruct");
        assert!(matches!(rec.command, Some(Commands::Reconstruct { .. })));

        let gui = Cli::try_parse_from(["forma-veridica", "./my_project"]).expect("parse gui path");
        assert!(gui.command.is_none());
        assert_eq!(gui.path, Some(PathBuf::from("./my_project")));
    }

    #[test]
    fn reconstruct_yaml_with_empty_output_dir_loads_before_cli_override() {
        let base = std::env::temp_dir().join(format!(
            "forma_veridica_cli_yaml_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("temp dir");
        let yaml = r#"cameras:
  - video_path: /tmp/a.avi
    start_time_in_seconds: 0.0
  - video_path: /tmp/b.avi
    start_time_in_seconds: 0.0
calibration_path: /tmp/calib.yaml
output_dir: ""
params:
  frame_step: 5
"#;
        let cfg_path = base.join("recon.yaml");
        std::fs::write(&cfg_path, yaml).expect("write yaml");
        let mut cfg = ReconstructionConfig::load_yaml_unchecked(&cfg_path).expect("unchecked load");
        cfg.output_dir = base.join("clouds");
        assert!(cfg.validate().is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }
}
