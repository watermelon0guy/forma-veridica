//! Ненавязчивые уведомления (тосты) в правом нижнем углу экрана.

use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, Area, CornerRadius, Frame, Margin, Order, RichText, Stroke, Vec2, pos2};

use crate::icons::{Icon, ghost_icon_button, paint_icon};
use crate::theme::{Palette, font_semibold};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastLevel {
    Info,
    Success,
    Warning,
    Error,
}

#[derive(Debug, Clone)]
struct ToastEntry {
    id: u64,
    level: ToastLevel,
    title: String,
    detail: Option<String>,
    expires_at: Instant,
}

#[derive(Default)]
pub struct ToastManager {
    entries: Vec<ToastEntry>,
    next_id: u64,
}

impl ToastManager {
    pub fn push(&mut self, level: ToastLevel, title: impl Into<String>, detail: Option<String>) {
        let ttl = match level {
            ToastLevel::Info | ToastLevel::Success => Duration::from_secs(4),
            ToastLevel::Warning => Duration::from_secs(6),
            ToastLevel::Error => Duration::from_secs(9),
        };
        self.next_id += 1;
        self.entries.push(ToastEntry {
            id: self.next_id,
            level,
            title: title.into(),
            detail,
            expires_at: Instant::now() + ttl,
        });
        if self.entries.len() > 5 {
            self.entries.remove(0);
        }
    }

    pub fn info(&mut self, title: impl Into<String>) {
        self.push(ToastLevel::Info, title, None);
    }

    pub fn success(&mut self, title: impl Into<String>) {
        self.push(ToastLevel::Success, title, None);
    }

    pub fn warn(&mut self, title: impl Into<String>, detail: impl Into<String>) {
        self.push(ToastLevel::Warning, title, Some(detail.into()));
    }

    pub fn error(&mut self, title: impl Into<String>, detail: impl Into<String>) {
        self.push(ToastLevel::Error, title, Some(detail.into()));
    }

    /// Рисует активные уведомления поверх интерфейса и планирует перерисовку до их скрытия.
    pub fn show(&mut self, ctx: &egui::Context, p: &Palette) {
        let now = Instant::now();
        self.entries.retain(|e| e.expires_at > now);
        if self.entries.is_empty() {
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(250));

        let mut dismiss_id: Option<u64> = None;

        Area::new(egui::Id::unique("fv_toasts"))
            .order(Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-16.0, -44.0))
            .show(ctx, |ui| {
                ui.set_max_width(380.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    for entry in &self.entries {
                        let (fg, icon) = match entry.level {
                            ToastLevel::Info => (p.accent, Icon::Alert),
                            ToastLevel::Success => (p.ok, Icon::Check),
                            ToastLevel::Warning => (p.warn, Icon::Alert),
                            ToastLevel::Error => (p.err, Icon::Alert),
                        };
                        let resp = Frame::new()
                            .fill(p.bg_card)
                            .stroke(Stroke::new(1.0, p.border_strong))
                            .corner_radius(CornerRadius::ZERO)
                            .inner_margin(Margin {
                                left: 13,
                                right: 10,
                                top: 8,
                                bottom: 8,
                            })
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let (icon_rect, _) =
                                        ui.allocate_exact_size(Vec2::splat(16.0), egui::Sense::hover());
                                    paint_icon(ui.painter(), icon_rect, icon, fg);
                                    ui.vertical(|ui| {
                                        ui.set_max_width(296.0);
                                        ui.label(
                                            RichText::new(&entry.title)
                                                .font(font_semibold(12.5))
                                                .color(p.text_primary),
                                        );
                                        if let Some(detail) = &entry.detail {
                                            ui.label(
                                                RichText::new(detail)
                                                    .size(11.5)
                                                    .color(p.text_secondary),
                                            );
                                        }
                                    });
                                    if ghost_icon_button(ui, p, Icon::Close, "Закрыть").clicked() {
                                        dismiss_id = Some(entry.id);
                                    }
                                });
                            });
                        let r = resp.response.rect;
                        ui.painter().rect_filled(
                            egui::Rect::from_min_max(r.left_top(), pos2(r.left() + 3.0, r.bottom())),
                            CornerRadius::ZERO,
                            fg,
                        );
                    }
                });
            });

        if let Some(id) = dismiss_id {
            self.entries.retain(|e| e.id != id);
        }
    }
}
