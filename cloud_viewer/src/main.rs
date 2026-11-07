//! Просмотр последовательности облаков `frame_*.ply`, которые пишет пайплайн
//! реконструкции, как видео. Время сэмплов берётся из `tracks.csv` рядом с облаками,
//! по нему же ищется кадр видео камеры 0.

use std::path::PathBuf;

use clap::Parser;

mod app;
mod camera;
mod ply;
mod video;

#[derive(Parser)]
#[command(version, about = "Просмотр последовательности облаков frame_*.ply")]
struct Cli {
    /// Каталог с frame_*.ply (можно открыть и из окна)
    dir: Option<PathBuf>,
    /// Скорость проигрывания, кадров в секунду
    #[arg(long, default_value_t = 30.0)]
    fps: f32,
    /// С какого кадра начать (по порядку файлов, с нуля)
    #[arg(long, default_value_t = 0)]
    start: usize,
    /// Видео камеры 0: её кадр показывается под облаком
    #[arg(long)]
    video: Option<PathBuf>,
    /// Калибровка (YAML): интринсики и дисторсия камеры 0 для точного наложения
    #[arg(long)]
    calib: Option<PathBuf>,
    /// Сразу открыть вид камеры 0 с видео
    #[arg(long)]
    video_on: bool,
    /// Время первого облака в видео, с (только если рядом нет tracks.csv)
    #[arg(long, default_value_t = 0.0)]
    video_start: f64,
    /// Кадров видео на одно облако (только если рядом нет tracks.csv)
    #[arg(long, default_value_t = 1.0)]
    video_step: f64,
}

fn main() -> Result<(), eframe::Error> {
    // wgpu и zbus на уровне info засыпают консоль служебными сообщениями.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,cloud_viewer=info"))
        .init();
    let cli = Cli::parse();
    let opts = app::Options {
        dir: cli.dir,
        fps: cli.fps,
        start: cli.start,
        video: cli.video,
        calib: cli.calib,
        video_start: cli.video_start,
        video_step: cli.video_step,
        video_on: cli.video_on,
    };
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([800.0, 500.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Cloud viewer",
        options,
        Box::new(move |cc| Ok(Box::new(app::ViewerApp::new(&cc.egui_ctx, opts)))),
    )
}
