//! Строгие векторные иконки, рисуемые `egui::Painter` без зависимости от эмодзи.

use eframe::egui::{
    self, Color32, CornerRadius, Pos2, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2, pos2,
    vec2,
};

use crate::theme::{Palette, font_semibold};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Target,
    Camera,
    Cube,
    Layers,
    Folder,
    Save,
    Play,
    Pause,
    StepBack,
    StepForward,
    FastBack,
    FastForward,
    Brush,
    Eraser,
    Undo,
    Redo,
    Trash,
    Swap,
    ArrowUp,
    ArrowDown,
    Plus,
    Close,
    Sun,
    Moon,
    PanelRight,
    Check,
    Alert,
    Crosshair,
    Eye,
}

/// Рисует иконку в квадрате `rect` заданным цветом `color`.
pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = rect.width().min(rect.height());
    let c = rect.center();
    let r = s * 0.38;
    let stroke = Stroke::new((s * 0.1).clamp(1.25, 1.8), color);

    match icon {
        Icon::Target => {
            // Шахматная сетка 2x2 в рамке.
            let b = Rect::from_center_size(c, Vec2::splat(s * 0.72));
            painter.rect_stroke(b, CornerRadius::same(2), stroke, StrokeKind::Middle);
            let q = b.width() * 0.5;
            painter.rect_filled(Rect::from_min_size(b.min, vec2(q, q)), 0.0, color);
            painter.rect_filled(Rect::from_min_size(c, vec2(q, q)), 0.0, color);
        }
        Icon::Camera => {
            let body = Rect::from_center_size(
                c + vec2(-s * 0.08, 0.0),
                vec2(s * 0.54, s * 0.44),
            );
            painter.rect_stroke(body, CornerRadius::same(2), stroke, StrokeKind::Middle);
            let lens = [
                pos2(body.right() + s * 0.02, c.y - s * 0.08),
                pos2(rect.right() - s * 0.1, c.y - s * 0.18),
                pos2(rect.right() - s * 0.1, c.y + s * 0.18),
                pos2(body.right() + s * 0.02, c.y + s * 0.08),
            ];
            painter.line_segment([lens[0], lens[1]], stroke);
            painter.line_segment([lens[1], lens[2]], stroke);
            painter.line_segment([lens[2], lens[3]], stroke);
        }
        Icon::Cube => {
            // Изометрический куб.
            let top = pos2(c.x, c.y - r);
            let bot = pos2(c.x, c.y + r);
            let dx = r * 0.86;
            let dy = r * 0.48;
            let ul = pos2(c.x - dx, c.y - dy);
            let ur = pos2(c.x + dx, c.y - dy);
            let ll = pos2(c.x - dx, c.y + dy);
            let lr = pos2(c.x + dx, c.y + dy);
            for (a, b) in [
                (top, ur),
                (ur, lr),
                (lr, bot),
                (bot, ll),
                (ll, ul),
                (ul, top),
                (ul, c),
                (ur, c),
                (c, bot),
            ] {
                painter.line_segment([a, b], stroke);
            }
        }
        Icon::Layers => {
            let dx = r * 0.95;
            let dy = r * 0.38;
            let mid_y = c.y - r * 0.25;
            let pts = [
                pos2(c.x, mid_y - dy),
                pos2(c.x + dx, mid_y),
                pos2(c.x, mid_y + dy),
                pos2(c.x - dx, mid_y),
            ];
            for i in 0..4 {
                painter.line_segment([pts[i], pts[(i + 1) % 4]], stroke);
            }
            for shift in [r * 0.45, r * 0.85] {
                let l = pos2(c.x - dx * 0.88, mid_y + shift);
                let m = pos2(c.x, mid_y + dy + shift);
                let ri = pos2(c.x + dx * 0.88, mid_y + shift);
                painter.line_segment([l, m], stroke);
                painter.line_segment([m, ri], stroke);
            }
        }
        Icon::Folder => {
            let l = c.x - r;
            let ri = c.x + r;
            let t = c.y - r * 0.72;
            let b = c.y + r * 0.78;
            let tab_x = c.x - r * 0.1;
            let tab_y = t + r * 0.34;
            let poly = [
                pos2(l, t),
                pos2(tab_x - r * 0.15, t),
                pos2(tab_x, tab_y),
                pos2(ri, tab_y),
                pos2(ri, b),
                pos2(l, b),
            ];
            for i in 0..poly.len() {
                painter.line_segment([poly[i], poly[(i + 1) % poly.len()]], stroke);
            }
        }
        Icon::Save => {
            let b = Rect::from_center_size(c, Vec2::splat(s * 0.72));
            painter.rect_stroke(b, CornerRadius::same(2), stroke, StrokeKind::Middle);
            let top = Rect::from_min_max(
                pos2(b.left() + b.width() * 0.22, b.top()),
                pos2(b.right() - b.width() * 0.22, b.top() + b.height() * 0.36),
            );
            painter.rect_stroke(top, CornerRadius::same(1), stroke, StrokeKind::Middle);
            let bot = Rect::from_min_max(
                pos2(b.left() + b.width() * 0.2, b.bottom() - b.height() * 0.34),
                pos2(b.right() - b.width() * 0.2, b.bottom()),
            );
            painter.rect_stroke(bot, CornerRadius::same(1), stroke, StrokeKind::Middle);
        }
        Icon::Play => {
            let tri = vec![
                pos2(c.x - r * 0.55, c.y - r * 0.8),
                pos2(c.x + r * 0.85, c.y),
                pos2(c.x - r * 0.55, c.y + r * 0.8),
            ];
            painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        Icon::Pause => {
            let w = r * 0.42;
            let h = r * 1.5;
            painter.rect_filled(
                Rect::from_center_size(pos2(c.x - r * 0.42, c.y), vec2(w, h)),
                CornerRadius::same(1),
                color,
            );
            painter.rect_filled(
                Rect::from_center_size(pos2(c.x + r * 0.42, c.y), vec2(w, h)),
                CornerRadius::same(1),
                color,
            );
        }
        Icon::StepBack => {
            painter.line_segment(
                [pos2(c.x - r * 0.65, c.y - r * 0.7), pos2(c.x - r * 0.65, c.y + r * 0.7)],
                stroke,
            );
            let tri = vec![
                pos2(c.x + r * 0.65, c.y - r * 0.7),
                pos2(c.x - r * 0.4, c.y),
                pos2(c.x + r * 0.65, c.y + r * 0.7),
            ];
            painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        Icon::StepForward => {
            painter.line_segment(
                [pos2(c.x + r * 0.65, c.y - r * 0.7), pos2(c.x + r * 0.65, c.y + r * 0.7)],
                stroke,
            );
            let tri = vec![
                pos2(c.x - r * 0.65, c.y - r * 0.7),
                pos2(c.x + r * 0.4, c.y),
                pos2(c.x - r * 0.65, c.y + r * 0.7),
            ];
            painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        Icon::FastBack => {
            for ox in [-r * 0.35, r * 0.35] {
                let tri = vec![
                    pos2(c.x + ox + r * 0.4, c.y - r * 0.65),
                    pos2(c.x + ox - r * 0.45, c.y),
                    pos2(c.x + ox + r * 0.4, c.y + r * 0.65),
                ];
                painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
            }
        }
        Icon::FastForward => {
            for ox in [-r * 0.35, r * 0.35] {
                let tri = vec![
                    pos2(c.x + ox - r * 0.4, c.y - r * 0.65),
                    pos2(c.x + ox + r * 0.45, c.y),
                    pos2(c.x + ox - r * 0.4, c.y + r * 0.65),
                ];
                painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
            }
        }
        Icon::Brush => {
            painter.line_segment(
                [pos2(c.x + r * 0.8, c.y - r * 0.8), pos2(c.x - r * 0.15, c.y + r * 0.15)],
                Stroke::new(stroke.width * 1.4, color),
            );
            painter.circle_filled(pos2(c.x - r * 0.45, c.y + r * 0.45), r * 0.42, color);
        }
        Icon::Eraser => {
            let pts = [
                pos2(c.x - r * 0.15, c.y - r * 0.75),
                pos2(c.x + r * 0.85, c.y - r * 0.05),
                pos2(c.x + r * 0.15, c.y + r * 0.75),
                pos2(c.x - r * 0.85, c.y + r * 0.05),
            ];
            for i in 0..4 {
                painter.line_segment([pts[i], pts[(i + 1) % 4]], stroke);
            }
            painter.line_segment(
                [pos2(c.x - r * 0.35, c.y + r * 0.75), pos2(c.x + r * 0.85, c.y + r * 0.75)],
                stroke,
            );
        }
        Icon::Undo => {
            painter.line_segment([pos2(c.x - r * 0.65, c.y - r * 0.2), pos2(c.x + r * 0.45, c.y - r * 0.2)], stroke);
            painter.line_segment([pos2(c.x + r * 0.45, c.y - r * 0.2), pos2(c.x + r * 0.75, c.y + r * 0.25)], stroke);
            painter.line_segment([pos2(c.x + r * 0.75, c.y + r * 0.25), pos2(c.x + r * 0.35, c.y + r * 0.65)], stroke);
            painter.line_segment([pos2(c.x - r * 0.65, c.y - r * 0.2), pos2(c.x - r * 0.2, c.y - r * 0.65)], stroke);
            painter.line_segment([pos2(c.x - r * 0.65, c.y - r * 0.2), pos2(c.x - r * 0.2, c.y + r * 0.25)], stroke);
        }
        Icon::Redo => {
            painter.line_segment([pos2(c.x + r * 0.65, c.y - r * 0.2), pos2(c.x - r * 0.45, c.y - r * 0.2)], stroke);
            painter.line_segment([pos2(c.x - r * 0.45, c.y - r * 0.2), pos2(c.x - r * 0.75, c.y + r * 0.25)], stroke);
            painter.line_segment([pos2(c.x - r * 0.75, c.y + r * 0.25), pos2(c.x - r * 0.35, c.y + r * 0.65)], stroke);
            painter.line_segment([pos2(c.x + r * 0.65, c.y - r * 0.2), pos2(c.x + r * 0.2, c.y - r * 0.65)], stroke);
            painter.line_segment([pos2(c.x + r * 0.65, c.y - r * 0.2), pos2(c.x + r * 0.2, c.y + r * 0.25)], stroke);
        }
        Icon::Trash => {
            painter.line_segment([pos2(c.x - r * 0.85, c.y - r * 0.55), pos2(c.x + r * 0.85, c.y - r * 0.55)], stroke);
            painter.line_segment([pos2(c.x - r * 0.3, c.y - r * 0.85), pos2(c.x + r * 0.3, c.y - r * 0.85)], stroke);
            let body = Rect::from_min_max(
                pos2(c.x - r * 0.6, c.y - r * 0.55),
                pos2(c.x + r * 0.6, c.y + r * 0.85),
            );
            painter.rect_stroke(body, CornerRadius::same(1), stroke, StrokeKind::Middle);
            painter.line_segment([pos2(c.x - r * 0.2, c.y - r * 0.25), pos2(c.x - r * 0.2, c.y + r * 0.55)], stroke);
            painter.line_segment([pos2(c.x + r * 0.2, c.y - r * 0.25), pos2(c.x + r * 0.2, c.y + r * 0.55)], stroke);
        }
        Icon::Swap => {
            // Две встречные стрелки вверх/вниз.
            let lx = c.x - r * 0.4;
            let rx = c.x + r * 0.4;
            painter.line_segment([pos2(lx, c.y - r * 0.7), pos2(lx, c.y + r * 0.7)], stroke);
            painter.line_segment([pos2(lx, c.y - r * 0.7), pos2(lx - r * 0.35, c.y - r * 0.3)], stroke);
            painter.line_segment([pos2(lx, c.y - r * 0.7), pos2(lx + r * 0.35, c.y - r * 0.3)], stroke);
            painter.line_segment([pos2(rx, c.y - r * 0.7), pos2(rx, c.y + r * 0.7)], stroke);
            painter.line_segment([pos2(rx, c.y + r * 0.7), pos2(rx - r * 0.35, c.y + r * 0.3)], stroke);
            painter.line_segment([pos2(rx, c.y + r * 0.7), pos2(rx + r * 0.35, c.y + r * 0.3)], stroke);
        }
        Icon::ArrowUp => {
            painter.line_segment([pos2(c.x, c.y - r * 0.7), pos2(c.x, c.y + r * 0.7)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.7), pos2(c.x - r * 0.5, c.y - r * 0.15)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.7), pos2(c.x + r * 0.5, c.y - r * 0.15)], stroke);
        }
        Icon::ArrowDown => {
            painter.line_segment([pos2(c.x, c.y - r * 0.7), pos2(c.x, c.y + r * 0.7)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.7), pos2(c.x - r * 0.5, c.y + r * 0.15)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.7), pos2(c.x + r * 0.5, c.y + r * 0.15)], stroke);
        }
        Icon::Plus => {
            painter.line_segment([pos2(c.x - r * 0.75, c.y), pos2(c.x + r * 0.75, c.y)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.75), pos2(c.x, c.y + r * 0.75)], stroke);
        }
        Icon::Close => {
            let d = r * 0.65;
            painter.line_segment([pos2(c.x - d, c.y - d), pos2(c.x + d, c.y + d)], stroke);
            painter.line_segment([pos2(c.x + d, c.y - d), pos2(c.x - d, c.y + d)], stroke);
        }
        Icon::Sun => {
            painter.circle_stroke(c, r * 0.45, stroke);
            for i in 0..8 {
                let a = (i as f32) * std::f32::consts::FRAC_PI_4;
                let (sa, ca) = a.sin_cos();
                let p0 = pos2(c.x + ca * r * 0.72, c.y + sa * r * 0.72);
                let p1 = pos2(c.x + ca * r * 1.0, c.y + sa * r * 1.0);
                painter.line_segment([p0, p1], stroke);
            }
        }
        Icon::Moon => {
            // Полумесяц двумя дугами-ломаными.
            let n = 12;
            let mut pts: Vec<Pos2> = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let a = 0.6 + (i as f32 / n as f32) * 4.5;
                pts.push(pos2(c.x + a.cos() * r * 0.85, c.y + a.sin() * r * 0.85));
            }
            for w in pts.windows(2) {
                painter.line_segment([w[0], w[1]], stroke);
            }
        }
        Icon::PanelRight => {
            let b = Rect::from_center_size(c, vec2(s * 0.78, s * 0.64));
            painter.rect_stroke(b, CornerRadius::same(2), stroke, StrokeKind::Middle);
            let split_x = b.right() - b.width() * 0.34;
            painter.line_segment([pos2(split_x, b.top()), pos2(split_x, b.bottom())], stroke);
        }
        Icon::Check => {
            painter.line_segment(
                [pos2(c.x - r * 0.75, c.y + r * 0.05), pos2(c.x - r * 0.15, c.y + r * 0.65)],
                stroke,
            );
            painter.line_segment(
                [pos2(c.x - r * 0.15, c.y + r * 0.65), pos2(c.x + r * 0.8, c.y - r * 0.6)],
                stroke,
            );
        }
        Icon::Alert => {
            let top = pos2(c.x, c.y - r * 0.85);
            let bl = pos2(c.x - r * 0.85, c.y + r * 0.75);
            let br = pos2(c.x + r * 0.85, c.y + r * 0.75);
            painter.line_segment([top, br], stroke);
            painter.line_segment([br, bl], stroke);
            painter.line_segment([bl, top], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 0.25), pos2(c.x, c.y + r * 0.25)], stroke);
            painter.circle_filled(pos2(c.x, c.y + r * 0.5), stroke.width * 0.6, color);
        }
        Icon::Crosshair => {
            painter.circle_stroke(c, r * 0.65, stroke);
            painter.line_segment([pos2(c.x - r * 1.0, c.y), pos2(c.x - r * 0.35, c.y)], stroke);
            painter.line_segment([pos2(c.x + r * 0.35, c.y), pos2(c.x + r * 1.0, c.y)], stroke);
            painter.line_segment([pos2(c.x, c.y - r * 1.0), pos2(c.x, c.y - r * 0.35)], stroke);
            painter.line_segment([pos2(c.x, c.y + r * 0.35), pos2(c.x, c.y + r * 1.0)], stroke);
        }
        Icon::Eye => {
            let l = pos2(c.x - r * 0.9, c.y);
            let ri = pos2(c.x + r * 0.9, c.y);
            let t = pos2(c.x, c.y - r * 0.62);
            let b = pos2(c.x, c.y + r * 0.62);
            painter.line_segment([l, t], stroke);
            painter.line_segment([t, ri], stroke);
            painter.line_segment([ri, b], stroke);
            painter.line_segment([b, l], stroke);
            painter.circle_filled(c, r * 0.28, color);
        }
    }
}

/// Квадратная кнопка с векторной иконкой и подсказкой при наведении.
pub fn icon_button(
    ui: &mut Ui,
    p: &Palette,
    icon: Icon,
    active: bool,
    tooltip: &str,
) -> Response {
    let size = Vec2::splat(26.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let enabled = ui.is_enabled();
        let pressed = enabled && response.is_pointer_button_down_on();
        let hovered = enabled && response.hovered();
        let fill = if !enabled {
            p.bg_panel
        } else if pressed {
            p.bg_active
        } else if active {
            p.accent_soft
        } else if hovered {
            p.bg_hover
        } else {
            p.bg_input
        };
        let border = if enabled && (pressed || active || hovered) {
            p.accent
        } else {
            p.border_subtle
        };
        let fg = if !enabled {
            p.text_muted
        } else if active {
            p.accent
        } else {
            p.text_primary
        };
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::ZERO,
            fill,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        paint_icon(painter, rect.shrink(4.0), icon, fg);
    }
    let response = if ui.is_enabled() {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    };
    response.on_hover_text(tooltip)
}

/// Переключатель-чип с векторной иконкой и текстом (высота 26 px, без сдвига ширины).
pub fn toggle_chip_icon(
    ui: &mut Ui,
    p: &Palette,
    icon: Icon,
    value: &mut bool,
    label: &str,
) -> Response {
    let selected = *value;
    let enabled = ui.is_enabled();
    let font = if selected {
        font_semibold(12.0)
    } else {
        egui::FontId::proportional(12.0)
    };
    let measure_w = ui
        .painter()
        .layout_no_wrap(
            label.to_owned(),
            font_semibold(12.0),
            Color32::PLACEHOLDER,
        )
        .size()
        .x;
    // Цвет текста применяем при отрисовке, иначе он запекается в galley.
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, Color32::PLACEHOLDER);
    let desired = vec2(measure_w + 32.0, 26.0);
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if response.clicked() {
        *value = !*value;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let active = *value;
        let pressed = enabled && response.is_pointer_button_down_on();
        let hovered = enabled && response.hovered();
        let painter = ui.painter();
        if pressed {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_active,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else if active {
            // На hover активного чипа подкладываем bg_hover под полупрозрачный accent_soft.
            if hovered {
                painter.rect_filled(rect, CornerRadius::ZERO, p.bg_hover);
            }
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.accent_soft,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else if hovered {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_hover,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_card,
                Stroke::new(1.0, p.border_subtle),
                StrokeKind::Inside,
            );
        }
        let icon_rect = Rect::from_center_size(
            pos2(rect.left() + 13.0, rect.center().y),
            Vec2::splat(13.0),
        );
        let icon_color = if active {
            p.accent
        } else if hovered || pressed {
            p.text_primary
        } else {
            p.text_secondary
        };
        paint_icon(painter, icon_rect, icon, icon_color);
        let text_color = if active || hovered || pressed {
            p.text_primary
        } else {
            p.text_secondary
        };
        let text_pos = pos2(
            rect.left() + 24.0,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, text_color);
    }
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

/// Компактная «прозрачная» кнопка-иконка без фоновой заливки в покое (для списков и шапок).
pub fn ghost_icon_button(ui: &mut Ui, p: &Palette, icon: Icon, tooltip: &str) -> Response {
    let size = Vec2::splat(24.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let enabled = ui.is_enabled();
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let pressed = enabled && response.is_pointer_button_down_on();
        let hovered = enabled && response.hovered();
        if pressed {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_active,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else if hovered {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_hover,
                Stroke::new(1.0, p.border_strong),
                StrokeKind::Inside,
            );
        }
        let fg = if hovered || pressed {
            p.text_primary
        } else {
            p.text_secondary
        };
        paint_icon(painter, rect.shrink(4.0), icon, fg);
    }
    let response = if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    };
    response.on_hover_text(tooltip)
}
