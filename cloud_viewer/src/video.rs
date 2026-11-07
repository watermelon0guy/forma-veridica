//! Кадр видео камеры 0 под облаком. Декодирование идёт в своём потоке: окно не
//! ждёт перемотки, а показывает последний готовый кадр.

use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use lib_cv::video::VideoPlayer;
use lib_ui::utils::dynamic_image_to_color_image;

type Decoded = Result<(f64, ColorImage), String>;

pub struct VideoView {
    requests: Sender<f64>,
    frames: Receiver<Decoded>,
    pub size: [usize; 2],
    pub fps: f64,
    pub duration: f64,
    pub texture: Option<TextureHandle>,
    requested: Option<f64>,
    pub shown: Option<f64>,
    pub error: Option<String>,
}

impl VideoView {
    pub fn open(path: &Path, ctx: &egui::Context) -> Result<Self, String> {
        let (req_tx, req_rx) = channel::<f64>();
        let (frame_tx, frame_rx) = channel::<Decoded>();
        let (meta_tx, meta_rx) = channel::<Result<([usize; 2], f64, f64), String>>();
        let ctx = ctx.clone();
        let path = path.to_path_buf();
        // Плеер живёт в потоке декодера: контексты ffmpeg не переносим между потоками.
        std::thread::spawn(move || {
            let mut player = match VideoPlayer::new(&path) {
                Ok(p) => p,
                Err(e) => {
                    let _ = meta_tx.send(Err(format!("{}: {e}", path.display())));
                    return;
                }
            };
            let (w, h) = player.size();
            let meta = ([w as usize, h as usize], player.nominal_fps() as f64, player.length_in_seconds());
            if meta_tx.send(Ok(meta)).is_err() {
                return;
            }
            while let Ok(mut target) = req_rx.recv() {
                // Пока декодировали, пользователь мог уйти дальше — берём последний запрос.
                loop {
                    match req_rx.try_recv() {
                        Ok(t) => target = t,
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => return,
                    }
                }
                let decoded = player
                    .seek_to_time(target)
                    .map(|()| (target, dynamic_image_to_color_image(player.dynamic_image())))
                    .map_err(|e| format!("{target:.3} с: {e}"));
                if frame_tx.send(decoded).is_err() {
                    return;
                }
                ctx.request_repaint();
            }
        });
        let (size, fps, duration) = meta_rx.recv().map_err(|_| "поток видео завершился".to_string())??;
        Ok(Self {
            requests: req_tx,
            frames: frame_rx,
            size,
            fps,
            duration,
            texture: None,
            requested: None,
            shown: None,
            error: None,
        })
    }

    /// Запросить кадр в момент `seconds` (шкала файла), если он ещё не запрошен.
    pub fn request(&mut self, seconds: f64) {
        if self.requested != Some(seconds) && (0.0..self.duration).contains(&seconds) {
            self.requested = Some(seconds);
            let _ = self.requests.send(seconds);
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(decoded) = self.frames.try_recv() {
            match decoded {
                Ok((t, image)) => {
                    match &mut self.texture {
                        Some(tex) => tex.set(image, TextureOptions::LINEAR),
                        None => self.texture = Some(ctx.load_texture("video", image, TextureOptions::LINEAR)),
                    }
                    self.shown = Some(t);
                    self.error = None;
                }
                Err(e) => self.error = Some(e),
            }
        }
    }
}
