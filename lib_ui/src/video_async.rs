//! Асинхронный видеоплеер для UI: FFmpeg живёт в выделенном потоке,
//! окно не блокируется при перемотке, а GPU-текстура обновляется только
//! при смене декодированного кадра.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use image::DynamicImage;
use lib_cv::video::VideoPlayer;

use crate::utils::dynamic_image_to_color_image;

#[derive(Debug, Clone, Copy)]
enum DecoderCmd {
    SeekTime { seq: u64, time: f64 },
    SeekFrame { seq: u64, frame: u64 },
    StepFrames { seq: u64, delta: i64 },
}

#[derive(Debug, Clone, Copy)]
enum BaseSeek {
    Time(f64),
    Frame(u64),
}

struct DecodedFrame {
    seq: u64,
    time_sec: f64,
    frame_idx: u64,
    color: ColorImage,
    image: Arc<DynamicImage>,
}

/// Метаданные открытого видеофайла.
#[derive(Debug, Clone)]
pub struct VideoMeta {
    pub path: PathBuf,
    pub size: [u32; 2],
    pub fps: f32,
    pub duration_sec: f64,
    pub max_seek_sec: f64,
    pub total_frames: u64,
}

fn estimated_frame_index(time_sec: f64, fps: f32, total_frames: u64) -> u64 {
    if !time_sec.is_finite() || time_sec <= 0.0 || !fps.is_finite() || fps <= 0.0 {
        return 0;
    }
    let idx = (time_sec * fps as f64).round().max(0.0) as u64;
    if total_frames > 0 {
        idx.min(total_frames.saturating_sub(1))
    } else {
        idx
    }
}

/// Фоновый декодер одного видео с кэшированной текстурой egui.
pub struct AsyncVideoPlayer {
    pub meta: VideoMeta,
    cmd_tx: Sender<DecoderCmd>,
    frame_rx: Receiver<Result<DecodedFrame, (u64, String)>>,
    pub texture: Option<TextureHandle>,
    pub last_image: Option<Arc<DynamicImage>>,
    pub current_time_sec: f64,
    pub current_frame: u64,
    pub frame_revision: u64,
    pub busy: bool,
    pub error: Option<String>,
    tex_name: String,
    /// Последнее запрошенное (уже зажатое к `[0, max_seek_sec]`) время.
    last_requested_time: Option<f64>,
    last_sent_seq: u64,
}

impl AsyncVideoPlayer {
    pub fn open(
        path: &Path,
        initial_time_sec: f64,
        tex_name: impl Into<String>,
        ctx: &egui::Context,
    ) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = channel::<DecoderCmd>();
        let (frame_tx, frame_rx) = channel::<Result<DecodedFrame, (u64, String)>>();
        let (meta_tx, meta_rx) =
            channel::<Result<(VideoMeta, DecodedFrame, Option<String>), String>>();

        let ctx_bg = ctx.clone();
        let path_buf = path.to_path_buf();
        let tex_name = tex_name.into();

        std::thread::spawn(move || {
            let mut player = match VideoPlayer::new(&path_buf) {
                Ok(p) => p,
                Err(e) => {
                    let _ = meta_tx.send(Err(format!("{}: {e}", path_buf.display())));
                    return;
                }
            };
            let mut initial_error = None;
            if initial_time_sec.is_finite() && initial_time_sec > 0.0 {
                let clamped = initial_time_sec.clamp(0.0, player.max_seek_time_seconds());
                if let Err(e) = player.seek_to_time(clamped) {
                    initial_error = Some(format!("{e}"));
                }
            }
            let (w, h) = player.size();
            let fps = player.nominal_fps();
            let total_frames = player.total_frames();
            let meta = VideoMeta {
                path: path_buf.clone(),
                size: [w, h],
                fps,
                duration_sec: player.length_in_seconds(),
                max_seek_sec: player.max_seek_time_seconds(),
                total_frames,
            };
            let img = Arc::new(player.dynamic_image().clone());
            let initial = DecodedFrame {
                seq: 0,
                time_sec: player.current_time_in_seconds,
                frame_idx: estimated_frame_index(player.current_time_in_seconds, fps, total_frames),
                color: dynamic_image_to_color_image(&img),
                image: img,
            };
            if meta_tx.send(Ok((meta, initial, initial_error))).is_err() {
                return;
            }
            ctx_bg.request_repaint();

            while let Ok(first_cmd) = cmd_rx.recv() {
                // Композитное схлопывание очереди:
                // - абсолютный SeekTime/SeekFrame перезаписывает `base` и обнуляет `step_delta`;
                // - StepFrames аккумулируется поверх `base` (так `(SeekTime(0), StepFrames(+1))`
                //   не теряет абсолютный переход!).
                let mut base: Option<BaseSeek> = None;
                let mut step_delta: i64 = 0;
                let mut last_seq: u64;

                let apply_cmd = |cmd: DecoderCmd, base: &mut Option<BaseSeek>, delta: &mut i64| -> u64 {
                    match cmd {
                        DecoderCmd::SeekTime { seq, time } => {
                            *base = Some(BaseSeek::Time(time));
                            *delta = 0;
                            seq
                        }
                        DecoderCmd::SeekFrame { seq, frame } => {
                            *base = Some(BaseSeek::Frame(frame));
                            *delta = 0;
                            seq
                        }
                        DecoderCmd::StepFrames { seq, delta: d } => {
                            *delta = delta.saturating_add(d);
                            seq
                        }
                    }
                };

                last_seq = apply_cmd(first_cmd, &mut base, &mut step_delta);
                loop {
                    match cmd_rx.try_recv() {
                        Ok(next) => {
                            last_seq = apply_cmd(next, &mut base, &mut step_delta);
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => return,
                    }
                }

                let mut res = match base {
                    Some(BaseSeek::Time(t)) => {
                        let clamped = t.clamp(0.0, player.max_seek_time_seconds());
                        player.seek_to_time(clamped)
                    }
                    Some(BaseSeek::Frame(f)) => player.seek_to_frame(f),
                    None => Ok(()),
                };
                if res.is_ok() && step_delta != 0 {
                    res = if step_delta > 0 {
                        player.rewind_forward(step_delta as u64)
                    } else {
                        player.rewind_backward(step_delta.unsigned_abs())
                    };
                }

                let packet = res
                    .map(|()| {
                        let img = Arc::new(player.dynamic_image().clone());
                        DecodedFrame {
                            seq: last_seq,
                            time_sec: player.current_time_in_seconds,
                            frame_idx: estimated_frame_index(
                                player.current_time_in_seconds,
                                fps,
                                total_frames,
                            ),
                            color: dynamic_image_to_color_image(&img),
                            image: img,
                        }
                    })
                    .map_err(|e| (last_seq, format!("{e}")));

                if frame_tx.send(packet).is_err() {
                    return;
                }
                ctx_bg.request_repaint();
            }
        });

        let (meta, initial, initial_error) = meta_rx
            .recv()
            .map_err(|_| "Поток видеодекодера завершился при открытии".to_owned())??;

        let texture = ctx.load_texture(&tex_name, initial.color, TextureOptions::LINEAR);
        Ok(Self {
            meta,
            cmd_tx,
            frame_rx,
            texture: Some(texture),
            last_image: Some(initial.image),
            current_time_sec: initial.time_sec,
            current_frame: initial.frame_idx,
            frame_revision: 1,
            busy: false,
            error: initial_error,
            tex_name,
            last_requested_time: None,
            last_sent_seq: 0,
        })
    }

    fn send_cmd(&mut self, cmd: DecoderCmd) {
        if self.cmd_tx.send(cmd).is_ok() {
            self.busy = true;
        } else {
            self.busy = false;
            self.error = Some("Поток видеодекодера остановлен".to_owned());
        }
    }

    pub fn seek_time(&mut self, seconds: f64) {
        let clamped = seconds.clamp(0.0, self.meta.max_seek_sec);
        self.last_requested_time = Some(clamped);
        self.last_sent_seq = self.last_sent_seq.wrapping_add(1);
        let seq = self.last_sent_seq;
        self.send_cmd(DecoderCmd::SeekTime { seq, time: clamped });
    }

    /// Целевое время, от которого нужно отталкиваться при быстрых последовательных шагах:
    /// пока декодер занят, берёт последний запрошенный timestamp, чтобы клики не терялись.
    pub fn target_time_sec(&self) -> f64 {
        if self.busy {
            self.last_requested_time.unwrap_or(self.current_time_sec)
        } else {
            self.current_time_sec
        }
    }

    /// Запрос времени для непрерывного проигрывания (сравнивает уже клампированное время,
    /// чтобы не спамить декодер у конца клипа).
    pub fn request_time_if_changed(&mut self, seconds: f64) {
        if !seconds.is_finite() {
            return;
        }
        let clamped = seconds.clamp(0.0, self.meta.max_seek_sec.max(0.0));
        if self
            .last_requested_time
            .is_some_and(|prev| (prev - clamped).abs() < 1e-6)
        {
            return;
        }
        self.seek_time(clamped);
    }

    pub fn seek_frame(&mut self, frame: u64) {
        self.last_requested_time = None;
        self.last_sent_seq = self.last_sent_seq.wrapping_add(1);
        let seq = self.last_sent_seq;
        self.send_cmd(DecoderCmd::SeekFrame { seq, frame });
    }

    pub fn step_frames(&mut self, delta: i64) {
        if delta == 0 {
            return;
        }
        self.last_requested_time = None;
        self.last_sent_seq = self.last_sent_seq.wrapping_add(1);
        let seq = self.last_sent_seq;
        self.send_cmd(DecoderCmd::StepFrames { seq, delta });
    }

    /// Забирает готовые кадры из фонового потока и обновляет GPU-текстуру (только при смене).
    /// Возвращает `true`, если пришёл новый кадр.
    pub fn poll(&mut self, ctx: &egui::Context) -> bool {
        let mut updated = false;
        loop {
            match self.frame_rx.try_recv() {
                Ok(Ok(frame)) => {
                    self.busy = frame.seq < self.last_sent_seq;
                    match &mut self.texture {
                        Some(tex) => tex.set(frame.color, TextureOptions::LINEAR),
                        None => {
                            self.texture = Some(ctx.load_texture(
                                &self.tex_name,
                                frame.color,
                                TextureOptions::LINEAR,
                            ));
                        }
                    }
                    self.current_time_sec = frame.time_sec;
                    self.current_frame = frame.frame_idx;
                    self.last_image = Some(frame.image);
                    self.frame_revision = self.frame_revision.wrapping_add(1);
                    self.error = None;
                    updated = true;
                }
                Ok(Err((seq, e))) => {
                    self.busy = seq < self.last_sent_seq;
                    // После ошибки не дедуплицируем повторную попытку seek на то же время.
                    self.last_requested_time = None;
                    self.error = Some(e);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.busy = false;
                    self.last_requested_time = None;
                    self.error = Some("Поток видеодекодера завершился".to_owned());
                    break;
                }
            }
        }
        updated
    }
}
