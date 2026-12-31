//! `forma-veridica` — единое приложение для многокамерной калибровки,
//! 3D-реконструкции траекторий и анализа облаков точек.
//!
//! Режимы запуска:
//! - `forma-veridica [path]` — GUI (опционально открывает папку проекта, YAML или каталог PLY);
//! - `forma-veridica calibrate <config.yaml> <output.yaml>` — headless калибровка;
//! - `forma-veridica reconstruct <config.yaml> <output_dir>` — headless реконструкция;
//! - `forma-veridica view <dir> [options]` - GUI сразу на вкладке 3D-просмотра;
//! - `forma-veridica update [--check] [--url <URL>] [-y|--yes]` - проверка/установка обновлений (при фиче `self-update`).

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
#[cfg(feature = "self-update")]
pub(crate) mod updater;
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
    /// Проверить или установить обновление приложения
    #[cfg(feature = "self-update")]
    Update {
        /// Только проверить наличие новой версии без установки
        #[arg(long)]
        check: bool,
        /// URL манифеста обновлений (перекрывает FORMA_VERIDICA_UPDATE_URL)
        #[arg(long)]
        url: Option<String>,
        /// Установить обновление без интерактивного подтверждения
        #[arg(long, short = 'y')]
        yes: bool,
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
        #[cfg(feature = "self-update")]
        Some(Commands::Update { check, url, yes }) => run_update_cli(check, url, yes),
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

#[cfg(feature = "self-update")]
fn sanitize_terminal_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                // CSI-последовательность: ESC '[' <параметры> <финальный байт 0x40..=0x7E>.
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC-последовательность: ESC ']' ... (BEL или ST = ESC '\').
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if ch == '\n' || ch == '\t' || !ch.is_control() {
            out.push(ch);
        }
    }
    out
}

#[cfg(feature = "self-update")]
fn run_update_cli(
    check: bool,
    url_override: Option<String>,
    yes: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let manifest_url = match url_override {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("Передан пустой --url для манифеста обновлений".into());
            }
            trimmed.to_owned()
        }
        None => updater::configured_manifest_url().ok_or_else(|| {
            format!(
                "URL манифеста обновлений не задан. Передайте --url <URL> или установите переменную окружения {}.",
                updater::UPDATE_URL_ENV
            )
        })?,
    };

    let info = match updater::check_for_update(&manifest_url)? {
        updater::CheckOutcome::UpToDate { current, latest } => {
            println!("Установлена актуальная версия {current} (доступная: {latest}).");
            return Ok(());
        }
        updater::CheckOutcome::Available(info) => info,
    };

    println!(
        "Доступно обновление: {} -> {}",
        info.current_version, info.latest_version
    );
    if let Some(size) = info.compressed_size {
        println!("Размер загрузки: {}", updater::format_bytes(size));
    }
    if let Some(url) = &info.release_url {
        println!("Страница релиза: {url}");
    }
    if let Some(notes) = &info.notes {
        let clean_notes = sanitize_terminal_text(notes);
        if !clean_notes.trim().is_empty() {
            println!("\nЧто нового:\n{clean_notes}");
        }
    }

    if check {
        return Ok(());
    }

    if !yes {
        use std::io::{IsTerminal, Write};
        if !std::io::stdin().is_terminal() {
            return Err(
                "Передайте флаг --yes для установки без интерактивного подтверждения".into(),
            );
        }
        print!("Установить обновление v{}? [y/N]: ", info.latest_version);
        std::io::stdout().flush()?;
        let mut answer = String::new();
        let read_bytes = std::io::stdin().read_line(&mut answer)?;
        if read_bytes == 0 {
            println!();
        }
        let normalized = answer.trim().to_lowercase();
        if !matches!(normalized.as_str(), "y" | "yes" | "д" | "да") {
            println!("Обновление отменено.");
            return Ok(());
        }
    }

    let cancel = AtomicBool::new(false);
    let mut last_percent_step = 0u8;
    let mut last_mib_step = 0u64;
    const TWO_MIB: u64 = 2 * 1024 * 1024;

    let install_res = updater::download_and_install(&info, &cancel, |progress| {
        if let Some(total) = progress.total_bytes
            && total > 0
        {
            let pct = ((progress.downloaded_bytes.saturating_mul(100)) / total).min(100) as u8;
            let step = pct / 10;
            if step > last_percent_step {
                last_percent_step = step;
                eprintln!(
                    "Загрузка: {}% ({} / {})",
                    step * 10,
                    updater::format_bytes(progress.downloaded_bytes),
                    updater::format_bytes(total)
                );
            }
        } else {
            let step = progress.downloaded_bytes / TWO_MIB;
            if step > last_mib_step {
                last_mib_step = step;
                eprintln!("Загружено: {}", updater::format_bytes(progress.downloaded_bytes));
            }
        }
    });

    if let Err(err) = install_res {
        if err.is_permission_denied() {
            let mut msg = format!(
                "{err}\nПодсказка: каталог приложения недоступен для записи - скачайте и установите обновление вручную."
            );
            if let Some(url) = &info.release_url {
                msg.push_str(&format!("\nСтраница релиза: {url}"));
            }
            return Err(msg.into());
        }
        return Err(err.into());
    }

    println!(
        "Обновление до версии {} установлено. Перезапустите forma-veridica.",
        info.latest_version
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

        // Разделитель `--` гарантирует открытие пути в GUI, а не разбор как флаг или подкоманду.
        let dash_path = Cli::try_parse_from(["forma-veridica", "--", "-weird-project"])
            .expect("parse dashed path after --");
        assert!(dash_path.command.is_none());
        assert_eq!(dash_path.path, Some(PathBuf::from("-weird-project")));

        let update_dir = Cli::try_parse_from(["forma-veridica", "--", "update"])
            .expect("parse 'update' path after --");
        assert!(update_dir.command.is_none());
        assert_eq!(update_dir.path, Some(PathBuf::from("update")));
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

    #[cfg(feature = "self-update")]
    #[test]
    fn cli_parses_update_subcommand_flags_and_defaults() {
        let parsed = Cli::try_parse_from([
            "forma-veridica",
            "update",
            "--check",
            "--url",
            "https://example.com/manifest.json",
            "-y",
        ])
        .expect("parse update with flags");
        match parsed.command {
            Some(Commands::Update { check, url, yes }) => {
                assert!(check);
                assert_eq!(url.as_deref(), Some("https://example.com/manifest.json"));
                assert!(yes);
            }
            _ => panic!("expected Commands::Update"),
        }

        let defaults = Cli::try_parse_from(["forma-veridica", "update"]).expect("parse defaults");
        match defaults.command {
            Some(Commands::Update { check, url, yes }) => {
                assert!(!check);
                assert_eq!(url, None);
                assert!(!yes);
            }
            _ => panic!("expected Commands::Update"),
        }

        let long_yes = Cli::try_parse_from(["forma-veridica", "update", "--yes"])
            .expect("parse --yes");
        assert!(matches!(
            long_yes.command,
            Some(Commands::Update {
                check: false,
                url: None,
                yes: true
            })
        ));
    }

    #[cfg(feature = "self-update")]
    #[test]
    fn sanitize_terminal_text_strips_escape_and_controls_but_keeps_cyrillic_and_whitespace() {
        let raw = "\x1b[31mИсправление\x1b[0m\r\n\tСтрока 2\x07\x1b]0;evil\x07 - ОК";
        let clean = super::sanitize_terminal_text(raw);
        assert_eq!(clean, "Исправление\n\tСтрока 2 - ОК");
        assert!(!clean.contains('\x1b'));
        assert!(!clean.contains('\r'));
    }
}
