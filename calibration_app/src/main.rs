use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

mod app;
mod ui;
use clap::{Parser, Subcommand};
use lib_cv::calibration::save_calibration_bundle;
use lib_pipeline::config::CalibrationConfig;

/// CLI часть для headless запуска
#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Headless-запуск калибровки
    Run {
        /// Путь к YAML к конфигу
        config_path: PathBuf,
        output_path: PathBuf,
    },
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let cli = Cli::parse();

    let result = match cli.command {
        Some(Commands::Run {
            config_path,
            output_path,
        }) => run_cli(config_path, output_path),
        None => run_gui().map_err(|e| e.into()),
    };

    match result {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli(config_path: PathBuf, output_path: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let mut config = CalibrationConfig::load_yaml(&config_path)
        .map_err(|e| format!("Ошибка загрузки конфига: {}", e))?;
    validate_cli_output_path(&output_path)
        .map_err(|e| format!("Некорректный путь сохранения: {}", e))?;
    config.output_path = output_path;
    let mut last_printed = 0u8;
    let mut on_progress = |p: f32| {
        let step = (p * 10.0) as u8;
        if step > last_printed {
            last_printed = step;
            eprintln!("Прогресс: {}%", step * 10);
        }
    };

    let calibration = lib_pipeline::runner::run_calibration(&config, &mut on_progress)
        .map_err(|e| format!("Ошибка калибровки: {}", e))?;
    if let Some(quality) = &calibration.quality {
        println!("{}", quality.format_cli_summary());
    }
    save_calibration_bundle(&config.output_path, &calibration)
        .map_err(|e| format!("Ошибка сохранения калибровки: {}", e))?;
    println!(
        "Калибровка закончена и сохранена по пути:\n{}",
        config.output_path.to_string_lossy()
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

fn run_gui() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1000.0, 700.0])
            .with_min_inner_size([800.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Calibration",
        options,
        Box::new(|_cc| Ok(Box::new(app::CalibrationApp::default()))),
    )
}

#[cfg(test)]
mod tests {
    use super::validate_cli_output_path;
    use std::path::PathBuf;

    #[test]
    fn validate_cli_output_path_checks_parent_and_directory() {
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
}
