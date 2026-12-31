//! Хостинг-агностичный модуль проверки, загрузки и самозамены исполняемого файла.
//!
//! Компилируется только при активной фиче `self-update` и не зависит от `egui`.
//! Поддерживает проверку `manifest.json`, строгую валидацию HTTPS/loopback URL,
//! потоковую загрузку с подсчётом SHA-256, распаковку Zstd с защитой от бомб
//! и безопасную замену текущего бинарного файла через `self_replace`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::{Host, Url};

/// Текущая версия приложения из `Cargo.toml`.
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Имя переменной окружения с URL манифеста обновлений.
pub const UPDATE_URL_ENV: &str = "FORMA_VERIDICA_UPDATE_URL";

/// Интервал автоматической проверки обновлений (12 часов).
pub const AUTO_CHECK_INTERVAL_SECS: u64 = 12 * 3600;

/// Максимальный допустимый размер скачиваемого артефакта (256 МиБ).
pub const MAX_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;

/// Максимальный допустимый размер распакованного исполняемого файла (512 МиБ).
pub const MAX_UNCOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;

/// Максимальный размер JSON-манифеста (1 МиБ).
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

/// Максимальный допустимый размер окна декодера Zstd (16 МиБ; `zstd -19` использует 8 МиБ).
const MAX_ZSTD_WINDOW_BYTES: u64 = 16 * 1024 * 1024;

/// Порог отката системных часов (сутки), выше которого сбрасываем ожидание автопроверки.
const CLOCK_ROLLBACK_RESET_SECS: u64 = 24 * 3600;

/// Минимальный интервал отправки обновлений прогресса загрузки в UI-канал.
const PROGRESS_EMIT_INTERVAL: Duration = Duration::from_millis(50);

/// Целевой triple текущей сборки, определяемый на этапе компиляции.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "windows",
    target_env = "msvc"
))]
pub const TARGET_TRIPLE: &str = "x86_64-pc-windows-msvc";

#[cfg(all(
    target_arch = "aarch64",
    target_os = "windows",
    target_env = "msvc"
))]
pub const TARGET_TRIPLE: &str = "aarch64-pc-windows-msvc";

#[cfg(all(
    target_arch = "x86_64",
    target_os = "windows",
    target_env = "gnu"
))]
pub const TARGET_TRIPLE: &str = "x86_64-pc-windows-gnu";

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
pub const TARGET_TRIPLE: &str = "x86_64-unknown-linux-gnu";

#[cfg(all(target_arch = "aarch64", target_os = "linux", target_env = "gnu"))]
pub const TARGET_TRIPLE: &str = "aarch64-unknown-linux-gnu";

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "musl"))]
pub const TARGET_TRIPLE: &str = "x86_64-unknown-linux-musl";

#[cfg(all(target_arch = "aarch64", target_os = "linux", target_env = "musl"))]
pub const TARGET_TRIPLE: &str = "aarch64-unknown-linux-musl";

#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
pub const TARGET_TRIPLE: &str = "x86_64-apple-darwin";

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub const TARGET_TRIPLE: &str = "aarch64-apple-darwin";

#[cfg(not(any(
    all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "aarch64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "x86_64", target_os = "windows", target_env = "gnu"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"),
    all(target_arch = "aarch64", target_os = "linux", target_env = "gnu"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "musl"),
    all(target_arch = "aarch64", target_os = "linux", target_env = "musl"),
    all(target_arch = "x86_64", target_os = "macos"),
    all(target_arch = "aarch64", target_os = "macos"),
)))]
pub const TARGET_TRIPLE: &str = "unknown";

/// Способ сжатия скачиваемого бинарного файла.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CompressionKind {
    Zstd,
    None,
}

/// JSON-манифест релиза.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub version: String,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub release_url: Option<String>,
    #[serde(default)]
    pub published_at: Option<String>,
    pub targets: BTreeMap<String, TargetAsset>,
}

/// Описание артефакта для конкретной целевой платформы.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetAsset {
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub compression: Option<CompressionKind>,
}

/// Валидированные сведения о доступном обновлении.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInfo {
    pub current_version: Version,
    pub latest_version: Version,
    pub notes: Option<String>,
    pub release_url: Option<String>,
    pub download_url: String,
    pub sha256: String,
    pub compressed_size: Option<u64>,
    pub compression: CompressionKind,
}

/// Итог проверки обновлений.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    UpToDate { current: Version, latest: Version },
    Available(UpdateInfo),
}

/// Текущий прогресс загрузки артефакта.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

impl DownloadProgress {
    /// Доля загрузки в диапазоне `0.0..=1.0`, если известен общий размер.
    pub fn fraction(&self) -> Option<f32> {
        let total = self.total_bytes?;
        if total == 0 {
            return None;
        }
        Some((self.downloaded_bytes as f64 / total as f64).clamp(0.0, 1.0) as f32)
    }
}

/// Ошибка проверки, загрузки или установки обновления.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateError {
    NoManifestUrl,
    InsecureUrl(String),
    Network(String),
    InvalidManifest(String),
    UnsupportedTarget { target: String },
    ChecksumMismatch { expected: String, actual: String },
    SizeLimitExceeded { limit_bytes: u64 },
    PermissionDenied { dir: PathBuf, detail: String },
    Cancelled,
    Io(String),
}

impl UpdateError {
    /// Возвращает `true`, если операция не удалась из-за нехватки прав записи в каталог установки.
    pub fn is_permission_denied(&self) -> bool {
        matches!(self, Self::PermissionDenied { .. })
    }
}

impl fmt::Display for UpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoManifestUrl => write!(f, "URL манифеста обновлений не настроен"),
            Self::InsecureUrl(url) => {
                write!(f, "Небезопасный URL обновления (требуется HTTPS): {url}")
            }
            Self::Network(msg) => {
                write!(f, "Сетевая ошибка при обращении к серверу обновлений: {msg}")
            }
            Self::InvalidManifest(msg) => write!(f, "Некорректный манифест обновления: {msg}"),
            Self::UnsupportedTarget { target } => {
                write!(f, "Для платформы {target} нет сборки в манифесте обновления")
            }
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "Контрольная сумма SHA-256 не совпала (ожидалось {expected}, получено {actual})"
            ),
            Self::SizeLimitExceeded { limit_bytes } => write!(
                f,
                "Превышен допустимый размер обновления (лимит {})",
                format_bytes(*limit_bytes)
            ),
            Self::PermissionDenied { dir, detail } => write!(
                f,
                "Нет прав на запись в каталог установки {}: {detail}",
                dir.display()
            ),
            Self::Cancelled => write!(f, "Загрузка обновления отменена"),
            Self::Io(msg) => write!(f, "Ошибка ввода-вывода при обновлении: {msg}"),
        }
    }
}

impl std::error::Error for UpdateError {}

/// Форматирует размер в байтах для отображения пользователю (например, `"18.4 МБ"`, `"512 КБ"`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} ГБ", value / GIB)
    } else if value >= MIB {
        format!("{:.1} МБ", value / MIB)
    } else if value >= KIB {
        format!("{:.0} КБ", value / KIB)
    } else {
        format!("{bytes} Б")
    }
}

/// Возвращает настроенный URL манифеста обновлений.
///
/// Приоритет: переменная окружения `FORMA_VERIDICA_UPDATE_URL` во время запуска,
/// затем compile-time значение `option_env!("FORMA_VERIDICA_UPDATE_URL")`.
pub fn configured_manifest_url() -> Option<String> {
    if let Ok(env_url) = std::env::var(UPDATE_URL_ENV) {
        let trimmed = env_url.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    if let Some(compile_time_url) = option_env!("FORMA_VERIDICA_UPDATE_URL") {
        let trimmed = compile_time_url.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

/// Текущее время в секундах от эпохи Unix.
pub fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Определяет, пора ли выполнять фоновую автопроверку обновлений.
///
/// Возвращает `true`, если проверок ещё не было, прошло не менее `AUTO_CHECK_INTERVAL_SECS`
/// секунд, либо системные часы откатились назад более чем на сутки (чтобы не заблокировать
/// автопроверку из-за повреждённой метки времени в будущем).
pub fn should_auto_check(last_checked_unix: Option<u64>, now_unix: u64) -> bool {
    let Some(last) = last_checked_unix else {
        return true;
    };
    if now_unix >= last {
        now_unix - last >= AUTO_CHECK_INTERVAL_SECS
    } else {
        last - now_unix > CLOCK_ROLLBACK_RESET_SECS
    }
}

fn is_loopback_host(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => false,
    }
}

/// Формирует безопасное представление URL для текста ошибки без логина и пароля.
fn redact_url_credentials(url: &Url) -> String {
    let mut sanitized = url.clone();
    let _ = sanitized.set_username("");
    let _ = sanitized.set_password(None);
    format!("URL содержит учётные данные ({sanitized})")
}

fn validate_transport_url(url: &Url, require_https: bool) -> Result<(), UpdateError> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(UpdateError::InsecureUrl(redact_url_credentials(url)));
    }
    if url.host().is_none() {
        return Err(UpdateError::InsecureUrl(url.to_string()));
    }
    match url.scheme() {
        "https" => Ok(()),
        "http" if !require_https && is_loopback_host(url) => Ok(()),
        _ => Err(UpdateError::InsecureUrl(url.to_string())),
    }
}

fn parse_and_validate_manifest_url(raw: &str) -> Result<Url, UpdateError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(UpdateError::NoManifestUrl);
    }
    let parsed = Url::parse(trimmed)
        .map_err(|e| UpdateError::InvalidManifest(format!("Некорректный URL манифеста: {e}")))?;
    validate_transport_url(&parsed, false)?;
    Ok(parsed)
}

fn sanitize_release_url(raw: Option<&str>, manifest_base_url: &Url) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return None;
    }
    let parsed = Url::parse(trimmed).ok()?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return None;
    }
    let require_https = manifest_base_url.scheme() == "https";
    validate_transport_url(&parsed, require_https).ok()?;
    Some(parsed.into())
}

fn normalize_sha256(raw: &str) -> Result<String, UpdateError> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(UpdateError::InvalidManifest(format!(
            "Поле sha256 должно содержать ровно 64 шестнадцатеричных символа, получено: '{raw}'"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn build_tls_config() -> ureq::tls::TlsConfig {
    ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build()
}

fn build_manifest_agent(https_only: bool, bypass_proxy: bool) -> ureq::Agent {
    // Для loopback HTTP запрещаем редиректы (0), чтобы локальный сервер не перенаправил на внешний HTTP.
    let max_redirects = if https_only { 10 } else { 0 };
    let mut builder = ureq::Agent::config_builder()
        .tls_config(build_tls_config())
        .https_only(https_only)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(20)))
        .timeout_global(Some(Duration::from_secs(30)))
        .max_redirects(max_redirects)
        .user_agent(format!("forma-veridica/{CURRENT_VERSION}"));
    if bypass_proxy {
        builder = builder.proxy(None);
    }
    ureq::Agent::new_with_config(builder.build())
}

fn build_download_agent(https_only: bool, bypass_proxy: bool) -> ureq::Agent {
    // Для loopback HTTP запрещаем редиректы (0), чтобы локальный сервер не перенаправил на внешний HTTP.
    let max_redirects = if https_only { 10 } else { 0 };
    let mut builder = ureq::Agent::config_builder()
        .tls_config(build_tls_config())
        .https_only(https_only)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .timeout_global(Some(Duration::from_secs(600)))
        .max_redirects(max_redirects)
        .accept_encoding("identity")
        .user_agent(format!("forma-veridica/{CURRENT_VERSION}"));
    if bypass_proxy {
        builder = builder.proxy(None);
    }
    ureq::Agent::new_with_config(builder.build())
}

fn check_http_success(status: ureq::http::StatusCode) -> Result<(), UpdateError> {
    if status.is_success() {
        return Ok(());
    }
    if status.is_redirection() {
        return Err(UpdateError::InsecureUrl(format!(
            "Редирект HTTP {} запрещён для незащищённого соединения",
            status.as_u16()
        )));
    }
    Err(UpdateError::Network(format!("HTTP {}", status.as_u16())))
}

fn map_ureq_error(err: ureq::Error) -> UpdateError {
    match err {
        ureq::Error::RequireHttpsOnly(url) => UpdateError::InsecureUrl(url),
        ureq::Error::BodyExceedsLimit(limit) => UpdateError::SizeLimitExceeded {
            limit_bytes: limit,
        },
        ureq::Error::Json(e) => {
            UpdateError::InvalidManifest(format!("Ошибка разбора JSON манифеста: {e}"))
        }
        ureq::Error::StatusCode(code) => UpdateError::Network(format!("HTTP {code}")),
        ureq::Error::Timeout(kind) => UpdateError::Network(format!("Таймаут запроса: {kind}")),
        ureq::Error::HostNotFound => {
            UpdateError::Network("Не удалось разрешить имя хоста".to_owned())
        }
        other => UpdateError::Network(other.to_string()),
    }
}

/// Убирает Windows verbatim-префикс `\\?\` для читаемого вывода каталога в сообщениях об ошибках.
fn format_dir_for_error(dir: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = dir.to_str() {
        if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{unc}"));
        }
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    dir.to_path_buf()
}

fn map_fs_error_for_dir(dir: &Path, err: io::Error) -> UpdateError {
    match err.kind() {
        io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem => {
            UpdateError::PermissionDenied {
                dir: format_dir_for_error(dir),
                detail: err.to_string(),
            }
        }
        _ => UpdateError::Io(err.to_string()),
    }
}

fn check_dir_writable(dir: &Path) -> Result<(), UpdateError> {
    let probe = tempfile::Builder::new()
        .prefix(".fv-write-check-")
        .tempfile_in(dir)
        .map_err(|e| map_fs_error_for_dir(dir, e))?;
    probe.close().map_err(|e| map_fs_error_for_dir(dir, e))?;
    Ok(())
}

/// Проверяет возможность записи в каталог установки текущего исполняемого файла.
pub fn can_write_install_dir() -> Result<PathBuf, UpdateError> {
    let exe = std::env::current_exe().map_err(|e| {
        UpdateError::Io(format!(
            "Не удалось определить путь к исполняемому файлу: {e}"
        ))
    })?;
    // Канонизируем на всех ОС, чтобы симлинки и Windows junction проверялись так же, как в self_replace.
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);

    let dir = exe
        .parent()
        .ok_or_else(|| {
            UpdateError::Io(format!(
                "Не удалось определить каталог установки для {}",
                exe.display()
            ))
        })?
        .to_path_buf();

    check_dir_writable(&dir)?;
    Ok(dir)
}

/// Валидирует разобранный манифест и сравнивает его версию с `current_version`.
fn evaluate_manifest(
    manifest: ReleaseManifest,
    manifest_base_url: &Url,
    current_version: &Version,
    target_triple: &str,
) -> Result<CheckOutcome, UpdateError> {
    let trimmed_ver = manifest.version.trim();
    let version_str = trimmed_ver.strip_prefix('v').unwrap_or(trimmed_ver);
    let latest_version = Version::parse(version_str).map_err(|e| {
        UpdateError::InvalidManifest(format!("Некорректная версия '{}': {e}", manifest.version))
    })?;

    // SemVer §10: build metadata (+build...) не влияет на старшинство версий.
    if latest_version.cmp_precedence(current_version).is_le() {
        return Ok(CheckOutcome::UpToDate {
            current: current_version.clone(),
            latest: latest_version,
        });
    }

    let asset = manifest
        .targets
        .get(target_triple)
        .ok_or_else(|| UpdateError::UnsupportedTarget {
            target: target_triple.to_owned(),
        })?;

    if let Some(size) = asset.size {
        if size == 0 {
            return Err(UpdateError::InvalidManifest(
                "Размер артефакта в манифесте не может быть равен 0".to_owned(),
            ));
        }
        if size > MAX_DOWNLOAD_BYTES {
            return Err(UpdateError::SizeLimitExceeded {
                limit_bytes: MAX_DOWNLOAD_BYTES,
            });
        }
    }

    let raw_asset_url = asset.url.trim();
    if raw_asset_url.is_empty() {
        return Err(UpdateError::InvalidManifest(
            "Пустой URL артефакта в манифесте".to_owned(),
        ));
    }

    // Относительные пути резолвятся строго относительно исходного URL манифеста.
    let resolved_url = manifest_base_url.join(raw_asset_url).map_err(|e| {
        UpdateError::InvalidManifest(format!(
            "Некорректный URL артефакта '{raw_asset_url}': {e}"
        ))
    })?;

    let require_https = manifest_base_url.scheme() == "https";
    validate_transport_url(&resolved_url, require_https)?;

    let sha256 = normalize_sha256(&asset.sha256)?;
    let compression = asset.compression.unwrap_or_else(|| {
        if resolved_url.path().to_ascii_lowercase().ends_with(".zst") {
            CompressionKind::Zstd
        } else {
            CompressionKind::None
        }
    });

    let release_url = sanitize_release_url(manifest.release_url.as_deref(), manifest_base_url);
    let notes = manifest
        .notes
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    Ok(CheckOutcome::Available(UpdateInfo {
        current_version: current_version.clone(),
        latest_version,
        notes,
        release_url,
        download_url: resolved_url.into(),
        sha256,
        compressed_size: asset.size,
        compression,
    }))
}

/// Загружает и валидирует `manifest.json` по указанному URL.
pub fn check_for_update(manifest_url: &str) -> Result<CheckOutcome, UpdateError> {
    let base_url = parse_and_validate_manifest_url(manifest_url)?;
    let current_version = Version::parse(CURRENT_VERSION).map_err(|e| {
        UpdateError::InvalidManifest(format!(
            "Некорректная текущая версия '{CURRENT_VERSION}': {e}"
        ))
    })?;
    let https_only = base_url.scheme() == "https";
    let bypass_proxy = is_loopback_host(&base_url);
    let agent = build_manifest_agent(https_only, bypass_proxy);

    let response = agent
        .get(base_url.as_str())
        .call()
        .map_err(map_ureq_error)?;
    check_http_success(response.status())?;

    // Сначала читаем сырые байты с жёстким лимитом, чтобы отличать >1 МиБ и обрыв сети от битого JSON.
    let raw = response
        .into_body()
        .into_with_config()
        .limit(MAX_MANIFEST_BYTES)
        .read_to_vec()
        .map_err(map_ureq_error)?;
    let manifest: ReleaseManifest = serde_json::from_slice(&raw)
        .map_err(|e| UpdateError::InvalidManifest(format!("Ошибка разбора JSON манифеста: {e}")))?;

    evaluate_manifest(manifest, &base_url, &current_version, TARGET_TRIPLE)
}

/// Обёртка над потоком HTTP-ответа: считает SHA-256 по скачанным байтам,
/// контролирует лимит размера, флаг отмены и отправляет прогресс.
struct MeteredHashingReader<'a, R, F> {
    inner: R,
    hasher: Sha256,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    max_download_bytes: u64,
    cancel: &'a AtomicBool,
    on_progress: F,
    abort_error: Option<UpdateError>,
}

impl<'a, R, F> MeteredHashingReader<'a, R, F> {
    fn new(
        inner: R,
        total_bytes: Option<u64>,
        max_download_bytes: u64,
        cancel: &'a AtomicBool,
        on_progress: F,
    ) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            downloaded_bytes: 0,
            total_bytes,
            max_download_bytes,
            cancel,
            on_progress,
            abort_error: None,
        }
    }

    fn take_abort_error(&mut self) -> Option<UpdateError> {
        self.abort_error.take()
    }

    fn finish_hash(self) -> String {
        hex::encode(self.hasher.finalize())
    }
}

impl<R: Read, F: FnMut(DownloadProgress)> Read for MeteredHashingReader<'_, R, F> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.abort_error.is_some() {
            return Err(io::Error::other("download aborted"));
        }
        loop {
            if self.cancel.load(Ordering::Acquire) {
                self.abort_error = Some(UpdateError::Cancelled);
                return Err(io::Error::other("download cancelled"));
            }
            match self.inner.read(buf) {
                Ok(0) => return Ok(0),
                Ok(n) => {
                    let next_total = self.downloaded_bytes.saturating_add(n as u64);
                    if next_total > self.max_download_bytes {
                        self.abort_error = Some(UpdateError::SizeLimitExceeded {
                            limit_bytes: self.max_download_bytes,
                        });
                        return Err(io::Error::other("download size limit exceeded"));
                    }
                    self.downloaded_bytes = next_total;
                    self.hasher.update(&buf[..n]);
                    (self.on_progress)(DownloadProgress {
                        downloaded_bytes: self.downloaded_bytes,
                        total_bytes: self.total_bytes,
                    });
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    if self.cancel.load(Ordering::Acquire) {
                        self.abort_error = Some(UpdateError::Cancelled);
                    } else if let Some(ureq::Error::BodyExceedsLimit(_)) =
                        e.get_ref().and_then(|r| r.downcast_ref::<ureq::Error>())
                    {
                        self.abort_error = Some(UpdateError::SizeLimitExceeded {
                            limit_bytes: self.max_download_bytes,
                        });
                    } else {
                        self.abort_error = Some(UpdateError::Network(e.to_string()));
                    }
                    return Err(e);
                }
            }
        }
    }
}

/// Однобайтовый буфер предпросмотра для определения EOF между Zstd-фреймами.
struct PeekOneReader<R> {
    inner: R,
    peeked: Option<u8>,
}

impl<R: Read> PeekOneReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            peeked: None,
        }
    }

    fn inner_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    fn into_inner(self) -> R {
        self.inner
    }

    /// Проверяет наличие следующего байта во входном потоке (`Ok(false)` означает EOF).
    fn has_more(&mut self) -> io::Result<bool> {
        if self.peeked.is_some() {
            return Ok(true);
        }
        let mut byte = [0u8; 1];
        match self.inner.read(&mut byte)? {
            0 => Ok(false),
            _ => {
                self.peeked = Some(byte[0]);
                Ok(true)
            }
        }
    }
}

impl<R: Read> Read for PeekOneReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some(byte) = self.peeked.take() {
            buf[0] = byte;
            return Ok(1);
        }
        self.inner.read(buf)
    }
}

/// Скачивает, проверяет и (при необходимости) распаковывает обновление в `dest_file`.
fn download_to_file<F>(
    info: &UpdateInfo,
    dest_file: &mut File,
    max_download_bytes: u64,
    max_uncompressed_bytes: u64,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<(), UpdateError>
where
    F: FnMut(DownloadProgress),
{
    if cancel.load(Ordering::Acquire) {
        return Err(UpdateError::Cancelled);
    }

    let url = Url::parse(info.download_url.trim())
        .map_err(|e| UpdateError::InvalidManifest(format!("Некорректный URL загрузки: {e}")))?;
    validate_transport_url(&url, false)?;
    let expected_sha256 = normalize_sha256(&info.sha256)?;

    if let Some(declared) = info.compressed_size
        && declared > max_download_bytes
    {
        return Err(UpdateError::SizeLimitExceeded {
            limit_bytes: max_download_bytes,
        });
    }

    let https_only = url.scheme() == "https";
    let bypass_proxy = is_loopback_host(&url);
    let agent = build_download_agent(https_only, bypass_proxy);

    let response = agent
        .get(url.as_str())
        .call()
        .map_err(map_ureq_error)?;
    check_http_success(response.status())?;

    if cancel.load(Ordering::Acquire) {
        return Err(UpdateError::Cancelled);
    }

    let content_length = response.body().content_length();
    if let Some(len) = content_length
        && len > max_download_bytes
    {
        return Err(UpdateError::SizeLimitExceeded {
            limit_bytes: max_download_bytes,
        });
    }

    let is_http_encoded = response
        .headers()
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| !v.eq_ignore_ascii_case("identity"));
    let total_bytes = if is_http_encoded {
        info.compressed_size
    } else {
        content_length.or(info.compressed_size)
    };
    on_progress(DownloadProgress {
        downloaded_bytes: 0,
        total_bytes,
    });

    // Жёсткий лимит на уровне ureq защищает и от Content-Encoding: gzip бомб.
    let body_reader = response
        .into_body()
        .into_with_config()
        .limit(max_download_bytes)
        .reader();
    let metered = MeteredHashingReader::new(
        body_reader,
        total_bytes,
        max_download_bytes,
        cancel,
        on_progress,
    );

    let mut written_bytes: u64 = 0;
    let mut decode_err: Option<UpdateError> = None;

    let actual_sha256 = match info.compression {
        CompressionKind::None => {
            let mut metered = metered;
            let mut buf = [0u8; 64 * 1024];
            loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(UpdateError::Cancelled);
                }
                let n = match metered.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e) => {
                        return Err(metered
                            .take_abort_error()
                            .unwrap_or_else(|| UpdateError::Network(e.to_string())));
                    }
                };
                written_bytes = written_bytes.saturating_add(n as u64);
                if written_bytes > max_uncompressed_bytes {
                    return Err(UpdateError::SizeLimitExceeded {
                        limit_bytes: max_uncompressed_bytes,
                    });
                }
                dest_file
                    .write_all(&buf[..n])
                    .map_err(|e| UpdateError::Io(e.to_string()))?;
            }
            metered.finish_hash()
        }
        CompressionKind::Zstd => {
            let mut peek = PeekOneReader::new(metered);
            let max_window = max_uncompressed_bytes.min(MAX_ZSTD_WINDOW_BYTES);

            // Поддерживаем однофреймовые и многофреймовые `.zst` потоки.
            'frames: loop {
                if cancel.load(Ordering::Acquire) {
                    return Err(UpdateError::Cancelled);
                }
                match peek.has_more() {
                    Ok(false) => break,
                    Ok(true) => {}
                    Err(e) => {
                        return Err(peek
                            .inner_mut()
                            .take_abort_error()
                            .unwrap_or_else(|| UpdateError::Network(e.to_string())));
                    }
                }

                let mut decoder = match ruzstd::decoding::StreamingDecoder::new_with_max_window_size(
                    &mut peek,
                    max_window,
                ) {
                    Ok(dec) => dec,
                    Err(e) => {
                        if let Some(abort) = peek.inner_mut().take_abort_error() {
                            return Err(abort);
                        }
                        if cancel.load(Ordering::Acquire) {
                            return Err(UpdateError::Cancelled);
                        }
                        if let ruzstd::decoding::errors::FrameDecoderError::WindowSizeTooBig {
                            max,
                            ..
                        } = e
                        {
                            return Err(UpdateError::SizeLimitExceeded { limit_bytes: max });
                        }
                        decode_err = Some(UpdateError::Io(format!(
                            "Ошибка инициализации Zstd-декодера: {e}"
                        )));
                        break;
                    }
                };

                // Если в заголовке Zstd-фрейма указан размер, превышающий суммарный лимит, отклоняем сразу.
                let declared_uncompressed = decoder.decoder.content_size();
                if declared_uncompressed > 0
                    && written_bytes.saturating_add(declared_uncompressed) > max_uncompressed_bytes
                {
                    return Err(UpdateError::SizeLimitExceeded {
                        limit_bytes: max_uncompressed_bytes,
                    });
                }

                let mut buf = [0u8; 64 * 1024];
                loop {
                    if cancel.load(Ordering::Acquire) {
                        return Err(UpdateError::Cancelled);
                    }
                    let n = match decoder.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(e) => {
                            drop(decoder);
                            if let Some(abort) = peek.inner_mut().take_abort_error() {
                                return Err(abort);
                            }
                            if cancel.load(Ordering::Acquire) {
                                return Err(UpdateError::Cancelled);
                            }
                            decode_err =
                                Some(UpdateError::Io(format!("Ошибка распаковки Zstd: {e}")));
                            break 'frames;
                        }
                    };
                    written_bytes = written_bytes.saturating_add(n as u64);
                    if written_bytes > max_uncompressed_bytes {
                        return Err(UpdateError::SizeLimitExceeded {
                            limit_bytes: max_uncompressed_bytes,
                        });
                    }
                    dest_file
                        .write_all(&buf[..n])
                        .map_err(|e| UpdateError::Io(e.to_string()))?;
                }

                // Проверяем встроенную XXH64-сумму каждого Zstd-фрейма, если она присутствует.
                if let (Some(expected), Some(actual)) = (
                    decoder.decoder.get_checksum_from_data(),
                    decoder.decoder.get_calculated_checksum(),
                ) && expected != actual
                {
                    decode_err = Some(UpdateError::Io(format!(
                        "Контрольная сумма Zstd-фрейма не совпала (ожидалось {expected:#010x}, получено {actual:#010x})"
                    )));
                    break;
                }
            }

            // При ошибке формата/XXH64 дочитываем остаток входного потока до EOF, чтобы сверить
            // полный SHA-256: сетевое повреждение даст ChecksumMismatch, а подписанный мусор - Io.
            if decode_err.is_some() {
                let mut drain_buf = [0u8; 8 * 1024];
                loop {
                    if cancel.load(Ordering::Acquire) {
                        return Err(UpdateError::Cancelled);
                    }
                    match peek.read(&mut drain_buf) {
                        Ok(0) => break,
                        Ok(_) => {}
                        Err(e) => {
                            return Err(peek
                                .inner_mut()
                                .take_abort_error()
                                .unwrap_or_else(|| UpdateError::Network(e.to_string())));
                        }
                    }
                }
            }

            peek.into_inner().finish_hash()
        }
    };

    if cancel.load(Ordering::Acquire) {
        return Err(UpdateError::Cancelled);
    }

    if actual_sha256 != expected_sha256 {
        return Err(UpdateError::ChecksumMismatch {
            expected: expected_sha256,
            actual: actual_sha256,
        });
    }

    if let Some(err) = decode_err {
        return Err(err);
    }

    if written_bytes == 0 {
        return Err(UpdateError::Io("Скачанный файл обновления пуст".to_owned()));
    }

    Ok(())
}

/// Скачивает, проверяет контрольную сумму и заменяет текущий исполняемый файл.
pub fn download_and_install(
    info: &UpdateInfo,
    cancel: &AtomicBool,
    on_progress: impl FnMut(DownloadProgress),
) -> Result<(), UpdateError> {
    let install_dir = can_write_install_dir()?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".fv-update-")
        .suffix(if cfg!(windows) { ".exe" } else { ".bin" })
        .tempfile_in(&install_dir)
        .map_err(|e| map_fs_error_for_dir(&install_dir, e))?;

    download_to_file(
        info,
        tmp.as_file_mut(),
        MAX_DOWNLOAD_BYTES,
        MAX_UNCOMPRESSED_BYTES,
        cancel,
        on_progress,
    )?;

    tmp.as_file()
        .sync_data()
        .map_err(|e| map_fs_error_for_dir(&install_dir, e))?;

    // Последняя проверка отмены непосредственно перед подменой исполняемого файла.
    if cancel.load(Ordering::Acquire) {
        return Err(UpdateError::Cancelled);
    }

    // Критично для Windows: закрываем дескриптор временного файла до вызова self_replace.
    // TempPath гарантирует удаление временного файла при выходе из функции.
    let temp_path = tmp.into_temp_path();
    self_replace::self_replace(&temp_path)
        .map_err(|e| map_fs_error_for_dir(&install_dir, e))?;
    Ok(())
}

/// На Linux `/proc/self/exe` после `self_replace` получает суффикс `" (deleted)"`.
/// Работает на сырых байтах `OsStr`, не требуя валидного UTF-8 в пути.
#[cfg(any(target_os = "linux", all(unix, test)))]
fn strip_linux_deleted_suffix(exe: PathBuf) -> PathBuf {
    use std::ffi::OsString;
    use std::os::unix::ffi::{OsStrExt, OsStringExt};

    if !exe.exists()
        && let Some(stripped) = exe.as_os_str().as_bytes().strip_suffix(b" (deleted)")
    {
        let candidate = PathBuf::from(OsString::from_vec(stripped.to_vec()));
        if candidate.exists() {
            return candidate;
        }
    }
    exe
}

/// Собирает команду перезапуска с разделителем `--` перед путём,
/// чтобы пути вроде `-foo` или `update` не интерпретировались как флаги или подкоманды CLI.
fn build_restart_command(exe: &Path, reopen_path: Option<&Path>) -> Command {
    let mut cmd = Command::new(exe);
    if let Some(path) = reopen_path {
        cmd.arg("--").arg(path);
    }
    cmd
}

/// Запускает новый экземпляр приложения (после установки обновления).
pub fn spawn_restarted_process(reopen_path: Option<&Path>) -> Result<(), UpdateError> {
    let exe = std::env::current_exe().map_err(|e| {
        UpdateError::Io(format!(
            "Не удалось определить путь исполняемого файла для перезапуска: {e}"
        ))
    })?;
    #[cfg(target_os = "linux")]
    let exe = strip_linux_deleted_suffix(exe);

    let mut cmd = build_restart_command(&exe, reopen_path);
    cmd.spawn().map_err(|e| {
        UpdateError::Io(format!(
            "Не удалось запустить обновлённый процесс {}: {e}",
            exe.display()
        ))
    })?;
    Ok(())
}

/// Состояние конечного автомата автообновления для GUI.
#[derive(Debug, Clone)]
pub enum UpdateState {
    Idle,
    Checking {
        #[allow(dead_code)]
        manual: bool,
    },
    UpToDate {
        latest: Version,
        #[allow(dead_code)]
        manual: bool,
    },
    Available(UpdateInfo),
    Downloading {
        info: UpdateInfo,
        progress: DownloadProgress,
    },
    ReadyToRestart {
        info: UpdateInfo,
    },
    Failed {
        info: Option<UpdateInfo>,
        error: UpdateError,
        #[allow(dead_code)]
        manual: bool,
    },
}

/// События, возвращаемые [`UpdateManager::poll`] при завершении фоновых операций.
#[derive(Debug, Clone)]
pub enum UpdateEvent {
    UpToDate { latest: Version, manual: bool },
    UpdateAvailable { info: UpdateInfo, manual: bool },
    CheckFailed { error: UpdateError, manual: bool },
    InstallSucceeded(UpdateInfo),
    InstallCancelled(UpdateInfo),
    InstallFailed { info: UpdateInfo, error: UpdateError },
}

enum WorkerMsg {
    CheckFinished {
        manual: bool,
        result: Result<CheckOutcome, UpdateError>,
    },
    DownloadProgress(DownloadProgress),
    InstallFinished {
        info: UpdateInfo,
        result: Result<(), UpdateError>,
    },
}

enum ActiveJob {
    Check { manual: bool },
    Install { info: UpdateInfo },
}

/// RAII-гард: гарантирует пробуждение UI даже при панике фонового потока.
struct WakeOnDrop(Arc<dyn Fn() + Send + Sync>);

impl Drop for WakeOnDrop {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// RAII-гард: сбрасывает флаг работающей установки при любом выходе из потока.
struct ClearFlagOnDrop(Arc<AtomicBool>);

impl Drop for ClearFlagOnDrop {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Менеджер фоновых операций проверки и установки обновлений для GUI.
pub struct UpdateManager {
    state: UpdateState,
    rx: Option<mpsc::Receiver<WorkerMsg>>,
    cancel: Option<Arc<AtomicBool>>,
    active_job: Option<ActiveJob>,
    install_running: Arc<AtomicBool>,
}

impl Default for UpdateManager {
    fn default() -> Self {
        Self {
            state: UpdateState::Idle,
            rx: None,
            cancel: None,
            active_job: None,
            install_running: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl UpdateManager {
    pub fn state(&self) -> &UpdateState {
        &self.state
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self.state,
            UpdateState::Checking { .. } | UpdateState::Downloading { .. }
        )
    }

    /// Возвращает `true`, если активная загрузка уже помечена на отмену и завершается.
    pub fn is_cancelling(&self) -> bool {
        matches!(self.state, UpdateState::Downloading { .. })
            && self
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire))
    }

    #[allow(dead_code)]
    pub fn available_info(&self) -> Option<&UpdateInfo> {
        match &self.state {
            UpdateState::Available(info)
            | UpdateState::Downloading { info, .. }
            | UpdateState::ReadyToRestart { info }
            | UpdateState::Failed {
                info: Some(info), ..
            } => Some(info),
            _ => None,
        }
    }

    fn can_start_job(&self) -> bool {
        !self.is_busy()
            && !self.install_running.load(Ordering::Acquire)
            && !matches!(self.state, UpdateState::ReadyToRestart { .. })
    }

    pub fn start_check(
        &mut self,
        manifest_url: String,
        manual: bool,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) {
        if !self.can_start_job() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.state = UpdateState::Checking { manual };
        self.rx = Some(rx);
        self.cancel = None;
        self.active_job = Some(ActiveJob::Check { manual });

        let wake_on_spawn_err = Arc::clone(&wake);
        let spawn_res = std::thread::Builder::new()
            .name("fv-update-check".to_owned())
            .spawn(move || {
                // Порядок объявления важен: при выходе/панике сначала закроется `tx`, затем сработает `wake`.
                let _wake_guard = WakeOnDrop(wake);
                let tx = tx;
                let result = check_for_update(&manifest_url);
                let _ = tx.send(WorkerMsg::CheckFinished { manual, result });
            });

        if let Err(err) = spawn_res {
            let error = UpdateError::Io(format!("Не удалось запустить поток проверки: {err}"));
            let (err_tx, err_rx) = mpsc::channel();
            let _ = err_tx.send(WorkerMsg::CheckFinished {
                manual,
                result: Err(error),
            });
            self.rx = Some(err_rx);
            wake_on_spawn_err();
        }
    }

    pub fn start_install(&mut self, info: UpdateInfo, wake: Arc<dyn Fn() + Send + Sync>) {
        if !self.can_start_job() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let worker_info = info.clone();

        self.install_running.store(true, Ordering::Release);
        let worker_running = Arc::clone(&self.install_running);

        self.state = UpdateState::Downloading {
            progress: DownloadProgress {
                downloaded_bytes: 0,
                total_bytes: info.compressed_size,
            },
            info: info.clone(),
        };
        self.rx = Some(rx);
        self.cancel = Some(cancel);
        self.active_job = Some(ActiveJob::Install { info: info.clone() });

        let wake_on_spawn_err = Arc::clone(&wake);
        let spawn_res = std::thread::Builder::new()
            .name("fv-update-install".to_owned())
            .spawn(move || {
                // Обратный порядок Drop: `tx` закроется первым, затем сбросится `install_running`,
                // и только потом вызовется `wake()`, чтобы `poll()` сразу увидел итог.
                let _wake_guard = WakeOnDrop(Arc::clone(&wake));
                let _running_guard = ClearFlagOnDrop(worker_running);
                let tx = tx;

                let mut last_emit: Option<Instant> = None;
                let mut sent_complete = false;
                let tx_progress = tx.clone();
                let wake_progress = Arc::clone(&wake);
                let result = download_and_install(&worker_info, &worker_cancel, |progress| {
                    let now = Instant::now();
                    let is_complete = !sent_complete
                        && progress
                            .total_bytes
                            .is_some_and(|total| total > 0 && progress.downloaded_bytes >= total);
                    let should_emit = is_complete
                        || last_emit
                            .is_none_or(|prev| now.duration_since(prev) >= PROGRESS_EMIT_INTERVAL);
                    if should_emit {
                        if is_complete {
                            sent_complete = true;
                        }
                        last_emit = Some(now);
                        let _ = tx_progress.send(WorkerMsg::DownloadProgress(progress));
                        wake_progress();
                    }
                });
                let _ = tx.send(WorkerMsg::InstallFinished {
                    info: worker_info,
                    result,
                });
            });

        if let Err(err) = spawn_res {
            self.install_running.store(false, Ordering::Release);
            let error = UpdateError::Io(format!("Не удалось запустить поток установки: {err}"));
            let (err_tx, err_rx) = mpsc::channel();
            let _ = err_tx.send(WorkerMsg::InstallFinished {
                info,
                result: Err(error),
            });
            self.rx = Some(err_rx);
            self.cancel = None;
            wake_on_spawn_err();
        }
    }

    pub fn cancel_install(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.store(true, Ordering::Release);
        }
    }

    pub fn reset_to_available_or_idle(&mut self) {
        let next = match &self.state {
            UpdateState::Failed {
                info: Some(info), ..
            } => UpdateState::Available(info.clone()),
            UpdateState::Failed { info: None, .. } | UpdateState::UpToDate { .. } => {
                UpdateState::Idle
            }
            _ => return,
        };
        self.state = next;
    }

    pub fn dismiss(&mut self) {
        // Если идёт установка, не теряем канал и состояние до завершения фонового потока,
        // а запрашиваем отмену, чтобы не потерять событие ReadyToRestart и не допустить гонки.
        if matches!(self.state, UpdateState::Downloading { .. })
            || self.install_running.load(Ordering::Acquire)
        {
            self.cancel_install();
            return;
        }
        self.rx = None;
        self.cancel = None;
        self.active_job = None;
        self.state = UpdateState::Idle;
    }

    pub fn poll(&mut self) -> Vec<UpdateEvent> {
        let mut events = Vec::new();
        let Some(rx) = self.rx.take() else {
            return events;
        };

        let mut finished = false;
        let mut disconnected = false;

        loop {
            match rx.try_recv() {
                Ok(WorkerMsg::CheckFinished { manual, result }) => {
                    finished = true;
                    match result {
                        Ok(CheckOutcome::UpToDate { latest, .. }) => {
                            self.state = UpdateState::UpToDate {
                                latest: latest.clone(),
                                manual,
                            };
                            events.push(UpdateEvent::UpToDate { latest, manual });
                        }
                        Ok(CheckOutcome::Available(info)) => {
                            self.state = UpdateState::Available(info.clone());
                            events.push(UpdateEvent::UpdateAvailable { info, manual });
                        }
                        Err(error) => {
                            self.state = UpdateState::Failed {
                                info: None,
                                error: error.clone(),
                                manual,
                            };
                            events.push(UpdateEvent::CheckFailed { error, manual });
                        }
                    }
                }
                Ok(WorkerMsg::DownloadProgress(progress)) => {
                    if let UpdateState::Downloading { progress: cur, .. } = &mut self.state {
                        *cur = progress;
                    }
                }
                Ok(WorkerMsg::InstallFinished { info, result }) => {
                    finished = true;
                    match result {
                        Ok(()) => {
                            self.state = UpdateState::ReadyToRestart { info: info.clone() };
                            events.push(UpdateEvent::InstallSucceeded(info));
                        }
                        Err(UpdateError::Cancelled) => {
                            self.state = UpdateState::Available(info.clone());
                            events.push(UpdateEvent::InstallCancelled(info));
                        }
                        Err(error) => {
                            self.state = UpdateState::Failed {
                                info: Some(info.clone()),
                                error: error.clone(),
                                manual: true,
                            };
                            events.push(UpdateEvent::InstallFailed { info, error });
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }

        if finished {
            self.active_job = None;
            self.cancel = None;
        } else if disconnected {
            self.cancel = None;
            match self.active_job.take() {
                Some(ActiveJob::Check { manual }) => {
                    let error = UpdateError::Io(
                        "Фоновый поток проверки обновлений неожиданно завершился".to_owned(),
                    );
                    self.state = UpdateState::Failed {
                        info: None,
                        error: error.clone(),
                        manual,
                    };
                    events.push(UpdateEvent::CheckFailed { error, manual });
                }
                Some(ActiveJob::Install { info }) => {
                    let error = UpdateError::Io(
                        "Фоновый поток установки обновления неожиданно завершился".to_owned(),
                    );
                    self.state = UpdateState::Failed {
                        info: Some(info.clone()),
                        error: error.clone(),
                        manual: true,
                    };
                    events.push(UpdateEvent::InstallFailed { info, error });
                }
                None => {}
            }
        } else {
            self.rx = Some(rx);
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::net::TcpListener;
    use std::thread;

    const VALID_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn sha256_hex(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn make_manifest(version: &str, url: &str, sha256: &str) -> ReleaseManifest {
        let mut targets = BTreeMap::new();
        targets.insert(
            TARGET_TRIPLE.to_owned(),
            TargetAsset {
                url: url.to_owned(),
                sha256: sha256.to_owned(),
                size: Some(1234),
                compression: None,
            },
        );
        ReleaseManifest {
            version: version.to_owned(),
            notes: Some("Исправлены ошибки".to_owned()),
            release_url: Some("https://example.com/releases/v0.3.0".to_owned()),
            published_at: Some("2026-12-01T12:00:00Z".to_owned()),
            targets,
        }
    }

    fn make_update_info(download_url: String, sha256: String, compression: CompressionKind) -> UpdateInfo {
        UpdateInfo {
            current_version: Version::new(0, 2, 0),
            latest_version: Version::new(0, 3, 0),
            notes: None,
            release_url: None,
            download_url,
            sha256,
            compressed_size: None,
            compression,
        }
    }

    /// Поднимает одноразовый локальный HTTP/1.1-сервер на 127.0.0.1 с произвольными заголовками.
    fn spawn_http_server_with_headers(
        status_line: &'static str,
        extra_headers: &'static str,
        body: Vec<u8>,
        chunk_size: Option<usize>,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut reader = io::BufReader::new(stream.try_clone().expect("clone stream"));
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }

            let header = format!(
                "HTTP/1.1 {status_line}\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            if stream.write_all(header.as_bytes()).is_err() {
                return;
            }
            match chunk_size {
                Some(sz) if sz > 0 => {
                    for chunk in body.chunks(sz) {
                        if stream.write_all(chunk).is_err() {
                            return;
                        }
                        let _ = stream.flush();
                    }
                }
                _ => {
                    let _ = stream.write_all(&body);
                }
            }
            let _ = stream.flush();
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    fn spawn_http_server(
        status_line: &'static str,
        content_type: &'static str,
        body: Vec<u8>,
        chunk_size: Option<usize>,
    ) -> (String, thread::JoinHandle<()>) {
        let extra = match content_type {
            "application/json" => "Content-Type: application/json\r\n",
            "text/plain" => "Content-Type: text/plain\r\n",
            _ => "Content-Type: application/octet-stream\r\n",
        };
        spawn_http_server_with_headers(status_line, extra, body, chunk_size)
    }

    /// Собирает валидный Zstd-фрейм (RFC 8878) из RLE-блоков с заданным `window_exponent`.
    /// Размер окна равен `1 << (10 + window_exponent)` байт.
    fn build_rle_zstd_frame_with_window(
        blocks: usize,
        block_size: u32,
        fill_byte: u8,
        window_exponent: u8,
    ) -> Vec<u8> {
        assert!(blocks > 0 && block_size > 0 && block_size <= 128 * 1024);
        assert!(window_exponent < 32);
        let mut out = Vec::with_capacity(6 + blocks * 4);
        out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]);
        out.push(0x00);
        out.push(window_exponent << 3);
        for i in 0..blocks {
            let last_bit = u32::from(i + 1 == blocks);
            // Block_Type = 1 (RLE_Block).
            let hdr = (block_size << 3) | (1 << 1) | last_bit;
            out.push((hdr & 0xFF) as u8);
            out.push(((hdr >> 8) & 0xFF) as u8);
            out.push(((hdr >> 16) & 0xFF) as u8);
            out.push(fill_byte);
        }
        out
    }

    fn build_rle_zstd_frame(blocks: usize, block_size: u32, fill_byte: u8) -> Vec<u8> {
        // Exponent=6 -> окно 64 КиБ.
        build_rle_zstd_frame_with_window(blocks, block_size, fill_byte, 6)
    }

    /// Собирает Zstd Raw-фрейм с заданной 4-байтовой контрольной суммой (для проверки mismatch).
    fn build_raw_zstd_frame_with_checksum(payload: &[u8], checksum: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(13 + payload.len());
        out.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]);
        out.push(0x04);
        out.push(0x00);
        let hdr = ((payload.len() as u32) << 3) | 1;
        out.push((hdr & 0xFF) as u8);
        out.push(((hdr >> 8) & 0xFF) as u8);
        out.push(((hdr >> 16) & 0xFF) as u8);
        out.extend_from_slice(payload);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Собирает компактный валидный RFC 1952 GZIP-поток (fixed-Huffman DEFLATE):
    /// `1 + 258 * chunks` байт значения `byte` (для `byte <= 143`) сжимаются в ~30 байт.
    fn build_gzip_repeated_byte(byte: u8, chunks: usize) -> (Vec<u8>, usize) {
        assert!(byte <= 143);
        let total_len = 1 + 258 * chunks;
        let mut gz = vec![0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff];

        let mut bit_buf: u32 = 0;
        let mut bit_len: u8 = 0;
        let mut push_lsb = |val: u32, count: u8, out: &mut Vec<u8>| {
            bit_buf |= val << bit_len;
            bit_len += count;
            while bit_len >= 8 {
                out.push((bit_buf & 0xff) as u8);
                bit_buf >>= 8;
                bit_len -= 8;
            }
        };
        // BFINAL = 1, BTYPE = 01 (fixed Huffman).
        push_lsb(1, 1, &mut gz);
        push_lsb(1, 2, &mut gz);

        let mut push_huff = |code: u16, count: u8, out: &mut Vec<u8>| {
            for shift in (0..count).rev() {
                let bit = u32::from((code >> shift) & 1);
                push_lsb(bit, 1, out);
            }
        };

        // Первый литерал (0..=143: 8-битный код 0x30 + byte).
        push_huff(0x30 + u16::from(byte), 8, &mut gz);
        // Повторяем (len=258 [код 285 -> 0xC5, 8 бит], dist=1 [код 0 -> 0, 5 бит]).
        for _ in 0..chunks {
            push_huff(0xC5, 8, &mut gz);
            push_huff(0, 5, &mut gz);
        }
        // Конец блока (код 256 -> 0, 7 бит).
        push_huff(0, 7, &mut gz);
        drop(push_huff);
        drop(push_lsb);
        if bit_len > 0 {
            gz.push((bit_buf & 0xff) as u8);
        }

        // IEEE CRC-32 + ISIZE.
        let mut crc: u32 = 0xFFFF_FFFF;
        for _ in 0..total_len {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        crc = !crc;
        gz.extend_from_slice(&crc.to_le_bytes());
        gz.extend_from_slice(&(total_len as u32).to_le_bytes());
        (gz, total_len)
    }

    #[test]
    fn manifest_parses_relative_and_absolute_urls_and_compression() {
        let base = Url::parse("https://releases.example.com/forma/manifest.json").unwrap();
        let current = Version::new(0, 2, 0);

        let manifest =
            make_manifest("v0.3.0", "bins/forma-0.3.0.ZST?sig=abc", &VALID_SHA.to_uppercase());
        let outcome = evaluate_manifest(manifest, &base, &current, TARGET_TRIPLE).expect("valid");
        match outcome {
            CheckOutcome::Available(info) => {
                assert_eq!(info.current_version, Version::new(0, 2, 0));
                assert_eq!(info.latest_version, Version::new(0, 3, 0));
                assert_eq!(
                    info.download_url,
                    "https://releases.example.com/forma/bins/forma-0.3.0.ZST?sig=abc"
                );
                assert_eq!(info.sha256, VALID_SHA);
                assert_eq!(info.compression, CompressionKind::Zstd);
                assert_eq!(
                    info.release_url.as_deref(),
                    Some("https://example.com/releases/v0.3.0")
                );
            }
            CheckOutcome::UpToDate { .. } => panic!("expected Available"),
        }

        let abs_manifest = make_manifest("0.4.0", "https://cdn.example.com/forma.exe", VALID_SHA);
        let outcome =
            evaluate_manifest(abs_manifest, &base, &current, TARGET_TRIPLE).expect("valid");
        match outcome {
            CheckOutcome::Available(info) => {
                assert_eq!(info.download_url, "https://cdn.example.com/forma.exe");
                assert_eq!(info.compression, CompressionKind::None);
            }
            CheckOutcome::UpToDate { .. } => panic!("expected Available"),
        }
    }

    #[test]
    fn rejects_non_loopback_http_credentials_and_https_to_http_downgrade() {
        assert!(matches!(
            parse_and_validate_manifest_url("http://example.com/manifest.json"),
            Err(UpdateError::InsecureUrl(_))
        ));
        assert!(matches!(
            parse_and_validate_manifest_url("http://localhost.evil.com/manifest.json"),
            Err(UpdateError::InsecureUrl(_))
        ));
        assert!(matches!(
            parse_and_validate_manifest_url("file:///etc/passwd"),
            Err(UpdateError::InsecureUrl(_))
        ));

        // Учётные данные в URL запрещены, а сырой пароль не должен утекать в текст ошибки.
        let cred_err =
            parse_and_validate_manifest_url("https://alice:s3cr3t-pass@example.com/manifest.json")
                .expect_err("credentials in URL must be rejected");
        assert!(matches!(cred_err, UpdateError::InsecureUrl(_)));
        let cred_msg = cred_err.to_string();
        assert!(
            !cred_msg.contains("s3cr3t-pass"),
            "сырой пароль не должен попадать в сообщение об ошибке: {cred_msg}"
        );
        assert!(
            !cred_msg.contains("alice"),
            "имя пользователя не должно попадать в сообщение об ошибке: {cred_msg}"
        );

        let user_only_err =
            parse_and_validate_manifest_url("https://alice@example.com/manifest.json")
                .expect_err("username in URL must be rejected");
        assert!(matches!(user_only_err, UpdateError::InsecureUrl(_)));

        // Loopback HTTP разрешён для локального тестирования.
        assert!(parse_and_validate_manifest_url("http://127.0.0.1:8080/manifest.json").is_ok());
        assert!(parse_and_validate_manifest_url("http://localhost:8080/manifest.json").is_ok());
        assert!(parse_and_validate_manifest_url("http://[::1]:8080/manifest.json").is_ok());

        // HTTPS манифест НЕ может указывать на HTTP артефакт (даже loopback!).
        let https_base = Url::parse("https://releases.example.com/manifest.json").unwrap();
        let current = Version::new(0, 2, 0);
        let downgrade_remote = make_manifest("0.3.0", "http://cdn.example.com/bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(downgrade_remote, &https_base, &current, TARGET_TRIPLE),
            Err(UpdateError::InsecureUrl(_))
        ));
        let downgrade_loopback =
            make_manifest("0.3.0", "http://127.0.0.1:8000/bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(downgrade_loopback, &https_base, &current, TARGET_TRIPLE),
            Err(UpdateError::InsecureUrl(_))
        ));

        // Loopback HTTP манифест не может указывать на внешний HTTP-хост.
        let loopback_base = Url::parse("http://127.0.0.1:8080/manifest.json").unwrap();
        let remote_http = make_manifest("0.3.0", "http://evil.example.com/bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(remote_http, &loopback_base, &current, TARGET_TRIPLE),
            Err(UpdateError::InsecureUrl(_))
        ));
    }

    #[test]
    fn sanitizes_release_url_schemes_credentials_and_control_chars() {
        let https_base = Url::parse("https://releases.example.com/manifest.json").unwrap();
        let loopback_base = Url::parse("http://127.0.0.1:8080/manifest.json").unwrap();

        assert_eq!(
            sanitize_release_url(Some("https://example.com/rel"), &https_base).as_deref(),
            Some("https://example.com/rel")
        );
        assert_eq!(sanitize_release_url(Some("file:///etc/passwd"), &https_base), None);
        assert_eq!(sanitize_release_url(Some("javascript:alert(1)"), &https_base), None);
        assert_eq!(sanitize_release_url(Some("http://example.com/rel"), &https_base), None);
        assert_eq!(sanitize_release_url(Some("http://127.0.0.1:8080/rel"), &https_base), None);
        assert_eq!(
            sanitize_release_url(Some("http://127.0.0.1:8080/rel"), &loopback_base).as_deref(),
            Some("http://127.0.0.1:8080/rel")
        );
        assert_eq!(sanitize_release_url(Some("http://example.com/rel"), &loopback_base), None);

        // Учётные данные и управляющие/пробельные символы внутри URL отбрасываются.
        assert_eq!(
            sanitize_release_url(Some("https://user:pass@example.com/rel"), &https_base),
            None
        );
        assert_eq!(
            sanitize_release_url(Some("https://example.com/rel\r\nX-Inject: 1"), &https_base),
            None
        );
        assert_eq!(
            sanitize_release_url(Some("https://example.com/rel\tfoo"), &https_base),
            None
        );
        assert_eq!(
            sanitize_release_url(Some("https://example.com/rel space"), &https_base),
            None
        );
    }

    #[test]
    fn version_comparison_semver_build_metadata_size_and_unsupported_target() {
        let base = Url::parse("https://releases.example.com/manifest.json").unwrap();
        let current = Version::new(0, 2, 0);

        // Та же версия, старая версия и версия с build metadata (SemVer §10) -> UpToDate.
        let same = make_manifest("v0.2.0", "bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(same, &base, &current, TARGET_TRIPLE),
            Ok(CheckOutcome::UpToDate { latest, .. }) if latest == Version::new(0, 2, 0)
        ));

        let with_build = make_manifest("0.2.0+build1", "bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(with_build, &base, &current, TARGET_TRIPLE),
            Ok(CheckOutcome::UpToDate { .. })
        ));

        let older = make_manifest("0.1.9", "bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(older, &base, &current, TARGET_TRIPLE),
            Ok(CheckOutcome::UpToDate { latest, .. }) if latest == Version::new(0, 1, 9)
        ));

        // Двойной префикс `vv` -> InvalidManifest.
        let double_v = make_manifest("vv0.3.0", "bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(double_v, &base, &current, TARGET_TRIPLE),
            Err(UpdateError::InvalidManifest(_))
        ));

        // Нулевой size -> InvalidManifest; size > MAX_DOWNLOAD_BYTES -> SizeLimitExceeded.
        let mut zero_size = make_manifest("0.3.0", "bin.zst", VALID_SHA);
        zero_size.targets.get_mut(TARGET_TRIPLE).unwrap().size = Some(0);
        assert!(matches!(
            evaluate_manifest(zero_size, &base, &current, TARGET_TRIPLE),
            Err(UpdateError::InvalidManifest(_))
        ));

        let mut huge_size = make_manifest("0.3.0", "bin.zst", VALID_SHA);
        huge_size.targets.get_mut(TARGET_TRIPLE).unwrap().size = Some(MAX_DOWNLOAD_BYTES + 1);
        assert_eq!(
            evaluate_manifest(huge_size, &base, &current, TARGET_TRIPLE),
            Err(UpdateError::SizeLimitExceeded {
                limit_bytes: MAX_DOWNLOAD_BYTES,
            })
        );

        // Невалидный sha256 -> InvalidManifest.
        let bad_sha = make_manifest("0.3.0", "bin.zst", "deadbeef");
        assert!(matches!(
            evaluate_manifest(bad_sha, &base, &current, TARGET_TRIPLE),
            Err(UpdateError::InvalidManifest(_))
        ));

        let non_hex_sha = make_manifest("0.3.0", "bin.zst", &"z".repeat(64));
        assert!(matches!(
            evaluate_manifest(non_hex_sha, &base, &current, TARGET_TRIPLE),
            Err(UpdateError::InvalidManifest(_))
        ));

        // Отсутствующий target -> UnsupportedTarget.
        let wrong_target = make_manifest("0.3.0", "bin.zst", VALID_SHA);
        assert!(matches!(
            evaluate_manifest(wrong_target, &base, &current, "wasm32-unknown-unknown"),
            Err(UpdateError::UnsupportedTarget { target }) if target == "wasm32-unknown-unknown"
        ));
    }

    #[test]
    fn should_auto_check_intervals_and_clock_rollback() {
        assert!(should_auto_check(None, 1_000));
        assert!(!should_auto_check(Some(1_000), 1_000));
        assert!(!should_auto_check(
            Some(1_000),
            1_000 + AUTO_CHECK_INTERVAL_SECS - 1
        ));
        assert!(should_auto_check(
            Some(1_000),
            1_000 + AUTO_CHECK_INTERVAL_SECS
        ));

        assert!(!should_auto_check(Some(200_000), 200_000 - 3_600));
        assert!(!should_auto_check(
            Some(200_000),
            200_000 - CLOCK_ROLLBACK_RESET_SECS
        ));
        assert!(should_auto_check(
            Some(200_000),
            200_000 - CLOCK_ROLLBACK_RESET_SECS - 1
        ));
    }

    #[test]
    fn http_check_for_update_success_404_redirect_and_oversized_chunked_manifest() {
        let manifest = make_manifest("v99.0.0", "forma-99.0.0.zst", VALID_SHA);
        let body = serde_json::to_vec(&manifest).expect("serialize manifest");
        let (base_url, handle) = spawn_http_server("200 OK", "application/json", body, None);

        let url = format!("{base_url}/releases/manifest.json");
        let outcome = check_for_update(&url).expect("check_for_update");
        handle.join().expect("server thread");

        match outcome {
            CheckOutcome::Available(info) => {
                assert_eq!(info.latest_version, Version::new(99, 0, 0));
                assert_eq!(
                    info.download_url,
                    format!("{base_url}/releases/forma-99.0.0.zst")
                );
                assert_eq!(info.compression, CompressionKind::Zstd);
                assert_eq!(info.sha256, VALID_SHA);
            }
            CheckOutcome::UpToDate { .. } => panic!("expected Available"),
        }

        // HTTP 404 -> UpdateError::Network.
        let (base_404, handle_404) =
            spawn_http_server("404 Not Found", "text/plain", b"not found".to_vec(), None);
        let err = check_for_update(&format!("{base_404}/manifest.json"))
            .expect_err("404 must fail");
        handle_404.join().expect("server thread");
        assert!(matches!(err, UpdateError::Network(ref m) if m.contains("404")));

        // Loopback HTTP 302 редирект на внешний HTTP должен отклоняться (max_redirects = 0).
        let (base_302, handle_302) = spawn_http_server_with_headers(
            "302 Found",
            "Location: http://evil.example.com/manifest.json\r\n",
            Vec::new(),
            None,
        );
        let err = check_for_update(&format!("{base_302}/manifest.json"))
            .expect_err("loopback redirect must be rejected");
        handle_302.join().expect("server thread");
        assert!(matches!(err, UpdateError::InsecureUrl(_)));

        // Чанкованный манифест размером > MAX_MANIFEST_BYTES -> SizeLimitExceeded (m4).
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let handle_big = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut reader = io::BufReader::new(stream.try_clone().expect("clone stream"));
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }
            let header =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            if stream.write_all(header.as_bytes()).is_err() {
                return;
            }
            let chunk = vec![b' '; 64 * 1024];
            let chunk_hdr = format!("{:x}\r\n", chunk.len());
            // 18 * 64 КиБ = 1.125 МиБ > MAX_MANIFEST_BYTES (1 МиБ).
            for _ in 0..18 {
                if stream.write_all(chunk_hdr.as_bytes()).is_err()
                    || stream.write_all(&chunk).is_err()
                    || stream.write_all(b"\r\n").is_err()
                {
                    return;
                }
            }
            let _ = stream.write_all(b"0\r\n\r\n");
        });
        let err = check_for_update(&format!("http://127.0.0.1:{}/manifest.json", addr.port()))
            .expect_err("oversized chunked manifest must fail");
        handle_big.join().expect("server thread");
        assert_eq!(
            err,
            UpdateError::SizeLimitExceeded {
                limit_bytes: MAX_MANIFEST_BYTES,
            }
        );
    }

    #[test]
    fn http_download_valid_zstd_and_multiframe_zstd() {
        // 1. Однофреймовый сжатый payload.
        let payload: Vec<u8> = (0u32..40_000).flat_map(|i| i.to_le_bytes()).collect();
        let compressed = ruzstd::encoding::compress_to_vec(
            &payload[..],
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        let digest = sha256_hex(&compressed);
        let compressed_len = compressed.len() as u64;

        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            compressed,
            Some(8 * 1024),
        );

        let mut info = make_update_info(format!("{base_url}/forma.zst"), digest, CompressionKind::Zstd);
        info.compressed_size = Some(compressed_len);

        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let cancel = AtomicBool::new(false);
        let mut progress_log = Vec::new();

        download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |p| progress_log.push(p),
        )
        .expect("zstd download_to_file");
        handle.join().expect("server thread");

        assert!(!progress_log.is_empty());
        let last = progress_log.last().unwrap();
        assert_eq!(last.downloaded_bytes, compressed_len);
        assert_eq!(last.total_bytes, Some(compressed_len));
        assert_eq!(last.fraction(), Some(1.0));
        assert_eq!(std::fs::read(tmp.path()).expect("read unpacked"), payload);

        // 2. Многофреймовый `.zst` (склейка двух независимых Zstd-фреймов).
        let part1 = b"first-zstd-frame-payload-1234567890".repeat(200);
        let part2 = b"second-zstd-frame-payload-abcdefghij".repeat(250);
        let mut multiframe = ruzstd::encoding::compress_to_vec(
            &part1[..],
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        multiframe.extend_from_slice(&ruzstd::encoding::compress_to_vec(
            &part2[..],
            ruzstd::encoding::CompressionLevel::Fastest,
        ));
        let mut expected_joined = part1;
        expected_joined.extend_from_slice(&part2);

        let mf_sha = sha256_hex(&multiframe);
        let (base_url, handle) =
            spawn_http_server("200 OK", "application/octet-stream", multiframe, None);
        let info = make_update_info(format!("{base_url}/multi.zst"), mf_sha, CompressionKind::Zstd);
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |_| {},
        )
        .expect("multi-frame zstd must unpack completely");
        handle.join().expect("server thread");
        assert_eq!(std::fs::read(tmp.path()).expect("read multi"), expected_joined);
    }

    #[test]
    fn http_download_detects_checksum_mismatch_zstd_checksum_and_trailing_garbage() {
        let cancel = AtomicBool::new(false);

        // 1. Неверный SHA-256 при сжатии None -> ChecksumMismatch.
        let raw_payload = b"forma-veridica-binary-payload".to_vec();
        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            raw_payload,
            None,
        );
        let info = make_update_info(
            format!("{base_url}/forma.bin"),
            VALID_SHA.to_owned(),
            CompressionKind::None,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |_| {},
        )
        .expect_err("must fail with ChecksumMismatch");
        handle.join().expect("server thread");
        assert!(matches!(err, UpdateError::ChecksumMismatch { .. }));

        // 2a. Мусор после Zstd-фрейма при sha256 чистого фрейма (порча в сети) -> ChecksumMismatch.
        let clean_zst = build_rle_zstd_frame(1, 64, b'X');
        let clean_sha = sha256_hex(&clean_zst);
        let mut with_garbage = clean_zst.clone();
        with_garbage.extend_from_slice(b"trailing-garbage");

        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            with_garbage.clone(),
            None,
        );
        let info = make_update_info(
            format!("{base_url}/forma.zst"),
            clean_sha,
            CompressionKind::Zstd,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |_| {},
        )
        .expect_err("trailing garbage with clean sha must fail with ChecksumMismatch");
        handle.join().expect("server thread");
        assert!(matches!(err, UpdateError::ChecksumMismatch { .. }));

        // 2b. Мусор после Zstd-фрейма при совпадающем sha256(frame + garbage) -> Io (отказ декодера).
        let garbage_sha = sha256_hex(&with_garbage);
        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            with_garbage,
            None,
        );
        let info = make_update_info(
            format!("{base_url}/signed-garbage.zst"),
            garbage_sha,
            CompressionKind::Zstd,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |_| {},
        )
        .expect_err("signed trailing garbage must be rejected as Io");
        handle.join().expect("server thread");
        assert!(matches!(err, UpdateError::Io(_)));

        // 3. Битая встроенная контрольная сумма Zstd-фрейма при совпадающем SHA-256 -> Io.
        let bad_zst_cksum = build_raw_zstd_frame_with_checksum(b"hello", 0xDEAD_BEEF);
        let zst_sha = sha256_hex(&bad_zst_cksum);
        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            bad_zst_cksum,
            None,
        );
        let info = make_update_info(
            format!("{base_url}/bad-cksum.zst"),
            zst_sha,
            CompressionKind::Zstd,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |_| {},
        )
        .expect_err("zstd frame checksum mismatch must fail");
        handle.join().expect("server thread");
        assert!(matches!(err, UpdateError::Io(_)));
    }

    #[test]
    fn http_download_enforces_download_gzip_zstd_bomb_and_window_limits() {
        let cancel = AtomicBool::new(false);

        // 1. Превышение max_download_bytes по Content-Length.
        let payload = vec![0x55u8; 4096];
        let digest = sha256_hex(&payload);
        let (base_url, handle) =
            spawn_http_server("200 OK", "application/octet-stream", payload, None);
        let info = make_update_info(format!("{base_url}/big.bin"), digest, CompressionKind::None);
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(&info, tmp.as_file_mut(), 1024, 64 * 1024, &cancel, |_| {})
            .expect_err("must exceed download limit");
        handle.join().expect("server thread");
        assert_eq!(err, UpdateError::SizeLimitExceeded { limit_bytes: 1024 });

        // 2. Content-Encoding: gzip (маленький wire Content-Length, но > max_download_bytes после gunzip) -> SizeLimitExceeded (M1).
        let (gz_body, expanded_len) = build_gzip_repeated_byte(b'A', 16);
        assert!(gz_body.len() < 128 && expanded_len > 4000);
        let gz_expanded_sha = sha256_hex(&vec![b'A'; expanded_len]);

        // Сначала убеждаемся, что при достаточном лимите этот gzip-поток валидно распаковывается.
        let (base_ok, handle_ok) = spawn_http_server_with_headers(
            "200 OK",
            "Content-Type: application/octet-stream\r\nContent-Encoding: gzip\r\n",
            gz_body.clone(),
            None,
        );
        let info_ok = make_update_info(
            format!("{base_ok}/ok.bin"),
            gz_expanded_sha.clone(),
            CompressionKind::None,
        );
        let mut tmp_ok = tempfile::NamedTempFile::new().expect("temp file");
        download_to_file(
            &info_ok,
            tmp_ok.as_file_mut(),
            8192,
            8192,
            &cancel,
            |_| {},
        )
        .expect("valid gzip stream must pass under generous limit");
        handle_ok.join().expect("server thread");
        assert_eq!(std::fs::read(tmp_ok.path()).unwrap().len(), expanded_len);

        // Теперь ограничиваем max_download_bytes = 1024 (wire-длина gz_body < 128, но после gunzip > 4000).
        let (base_gz, handle_gz) = spawn_http_server_with_headers(
            "200 OK",
            "Content-Type: application/octet-stream\r\nContent-Encoding: gzip\r\n",
            gz_body,
            None,
        );
        let info_gz = make_update_info(
            format!("{base_gz}/bomb.bin"),
            gz_expanded_sha,
            CompressionKind::None,
        );
        let mut tmp_gz = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(&info_gz, tmp_gz.as_file_mut(), 1024, 64 * 1024, &cancel, |_| {})
            .expect_err("gzip expansion beyond max_download_bytes must fail");
        handle_gz.join().expect("server thread");
        assert_eq!(err, UpdateError::SizeLimitExceeded { limit_bytes: 1024 });

        // 3. Zstd RLE-бомба с маленьким окном (64 КиБ): 16 * 64 КиБ = 1 МиБ > лимита 100 КиБ.
        let bomb = build_rle_zstd_frame(16, 64 * 1024, b'A');
        assert!(bomb.len() < 256);
        let bomb_sha = sha256_hex(&bomb);
        let (base_url, handle) =
            spawn_http_server("200 OK", "application/octet-stream", bomb, None);
        let info = make_update_info(format!("{base_url}/bomb.zst"), bomb_sha, CompressionKind::Zstd);
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let limit = 100 * 1024;
        let err = download_to_file(&info, tmp.as_file_mut(), 64 * 1024, limit, &cancel, |_| {})
            .expect_err("zstd RLE bomb must exceed uncompressed limit");
        handle.join().expect("server thread");
        assert_eq!(err, UpdateError::SizeLimitExceeded { limit_bytes: limit });

        // 4. Zstd RLE-бомба с окном 32 МиБ (> MAX_ZSTD_WINDOW_BYTES = 16 МиБ) отклоняется до аллокации (M6).
        let huge_window_bomb = build_rle_zstd_frame_with_window(1, 64 * 1024, b'B', 15);
        let hw_sha = sha256_hex(&huge_window_bomb);
        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            huge_window_bomb,
            None,
        );
        let info = make_update_info(
            format!("{base_url}/huge-window.zst"),
            hw_sha,
            CompressionKind::Zstd,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let err = download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |_| {},
        )
        .expect_err("zstd window > 16 MiB must be rejected");
        handle.join().expect("server thread");
        assert_eq!(
            err,
            UpdateError::SizeLimitExceeded {
                limit_bytes: MAX_ZSTD_WINDOW_BYTES,
            }
        );
    }

    #[test]
    fn http_download_enforces_streaming_limit_without_content_length() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut reader = io::BufReader::new(stream.try_clone().expect("clone stream"));
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                line.clear();
            }
            let header =
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n";
            if stream.write_all(header.as_bytes()).is_err() {
                return;
            }
            let _ = stream.write_all(&vec![0x77u8; 8192]);
            let _ = stream.flush();
        });

        let info = make_update_info(
            format!("http://127.0.0.1:{}/stream.bin", addr.port()),
            VALID_SHA.to_owned(),
            CompressionKind::None,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let cancel = AtomicBool::new(false);
        let err = download_to_file(&info, tmp.as_file_mut(), 2048, 64 * 1024, &cancel, |_| {})
            .expect_err("streaming limit must trigger");
        handle.join().expect("server thread");
        assert_eq!(err, UpdateError::SizeLimitExceeded { limit_bytes: 2048 });
    }

    #[test]
    fn http_download_supports_cancellation() {
        let payload = vec![0xABu8; 256 * 1024];
        let digest = sha256_hex(&payload);
        let (base_url, handle) = spawn_http_server(
            "200 OK",
            "application/octet-stream",
            payload,
            Some(4 * 1024),
        );
        let info = make_update_info(
            format!("{base_url}/cancel.bin"),
            digest,
            CompressionKind::None,
        );
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let cancel = AtomicBool::new(false);

        let err = download_to_file(
            &info,
            tmp.as_file_mut(),
            MAX_DOWNLOAD_BYTES,
            MAX_UNCOMPRESSED_BYTES,
            &cancel,
            |p| {
                if p.downloaded_bytes > 0 {
                    cancel.store(true, Ordering::Release);
                }
            },
        )
        .expect_err("must be cancelled mid-stream");
        handle.join().expect("server thread");
        assert_eq!(err, UpdateError::Cancelled);
    }

    #[test]
    fn build_restart_command_inserts_double_dash_before_reopen_path() {
        let exe = Path::new("/opt/forma-veridica/forma-veridica");

        let cmd_none = build_restart_command(exe, None);
        assert!(cmd_none.get_args().next().is_none());

        let cmd_flag = build_restart_command(exe, Some(Path::new("-weird")));
        let args_flag: Vec<_> = cmd_flag.get_args().collect();
        assert_eq!(args_flag, vec!["--", "-weird"]);

        let cmd_subcmd = build_restart_command(exe, Some(Path::new("update")));
        let args_subcmd: Vec<_> = cmd_subcmd.get_args().collect();
        assert_eq!(args_subcmd, vec!["--", "update"]);
    }

    #[test]
    fn update_manager_handles_disconnected_cancelling_ready_to_restart_and_panic_guards() {
        let mut mgr = UpdateManager::default();
        assert!(!mgr.is_busy());
        assert!(!mgr.is_cancelling());
        assert!(mgr.available_info().is_none());

        // 1. Паника потока проверки (sender сброшен без ответа).
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        drop(tx);
        mgr.state = UpdateState::Checking { manual: true };
        mgr.rx = Some(rx);
        mgr.active_job = Some(ActiveJob::Check { manual: true });
        assert!(mgr.is_busy());

        let events = mgr.poll();
        assert!(!mgr.is_busy());
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            UpdateEvent::CheckFailed { manual: true, .. }
        ));
        mgr.reset_to_available_or_idle();
        assert!(matches!(mgr.state(), UpdateState::Idle));

        // 2. is_cancelling и dismiss() во время Downloading не теряют состояние/канал.
        let info = make_update_info(
            "https://example.com/app.zst".to_owned(),
            VALID_SHA.to_owned(),
            CompressionKind::Zstd,
        );
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        mgr.state = UpdateState::Downloading {
            info: info.clone(),
            progress: DownloadProgress::default(),
        };
        mgr.rx = Some(rx);
        mgr.cancel = Some(Arc::clone(&cancel_flag));
        mgr.active_job = Some(ActiveJob::Install { info: info.clone() });
        mgr.install_running.store(true, Ordering::Release);

        assert!(!mgr.is_cancelling());
        mgr.dismiss();
        assert!(cancel_flag.load(Ordering::Acquire));
        assert!(mgr.is_cancelling());
        assert!(matches!(mgr.state(), UpdateState::Downloading { .. }));

        // Новый старт заблокирован, пока установка не завершилась.
        let noop_wake: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});
        mgr.start_check(
            "http://127.0.0.1:1/ignored.json".to_owned(),
            true,
            Arc::clone(&noop_wake),
        );
        assert!(matches!(mgr.state(), UpdateState::Downloading { .. }));

        // Паника потока установки -> InstallFailed, reset -> Available, dismiss -> Idle.
        drop(tx);
        mgr.install_running.store(false, Ordering::Release);
        let events = mgr.poll();
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], UpdateEvent::InstallFailed { .. }));
        assert!(!mgr.is_cancelling());
        assert_eq!(mgr.available_info(), Some(&info));

        mgr.reset_to_available_or_idle();
        assert!(matches!(mgr.state(), UpdateState::Available(i) if i == &info));

        // 3. ReadyToRestart защищён от повторных start_check и start_install.
        mgr.state = UpdateState::ReadyToRestart { info: info.clone() };
        mgr.start_check(
            "http://127.0.0.1:1/ignored.json".to_owned(),
            true,
            Arc::clone(&noop_wake),
        );
        assert!(matches!(mgr.state(), UpdateState::ReadyToRestart { .. }));
        mgr.start_install(info.clone(), Arc::clone(&noop_wake));
        assert!(matches!(mgr.state(), UpdateState::ReadyToRestart { .. }));

        // 4. RAII-гарды WakeOnDrop и ClearFlagOnDrop срабатывают при панике потока.
        let woken = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(true));
        let woken_c = Arc::clone(&woken);
        let running_c = Arc::clone(&running);
        let handle = thread::spawn(move || {
            let _wake = WakeOnDrop(Arc::new(move || {
                woken_c.store(true, Ordering::SeqCst);
            }));
            let _flag = ClearFlagOnDrop(running_c);
            panic!("simulated worker panic");
        });
        assert!(handle.join().is_err());
        assert!(woken.load(Ordering::SeqCst));
        assert!(!running.load(Ordering::Acquire));
    }

    #[test]
    fn update_manager_start_check_e2e_and_wake() {
        let manifest = make_manifest("v99.1.0", "forma-99.1.0.zst", VALID_SHA);
        let body = serde_json::to_vec(&manifest).expect("serialize manifest");
        let (base_url, handle) = spawn_http_server("200 OK", "application/json", body, None);

        let woken = Arc::new(AtomicBool::new(false));
        let woken_cb = Arc::clone(&woken);
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            woken_cb.store(true, Ordering::SeqCst);
        });

        let mut mgr = UpdateManager::default();
        mgr.start_check(format!("{base_url}/manifest.json"), true, Arc::clone(&wake));
        assert!(mgr.is_busy());

        mgr.start_check("http://127.0.0.1:1/ignored.json".to_owned(), false, wake);
        assert!(matches!(mgr.state(), UpdateState::Checking { manual: true }));

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut events = Vec::new();
        while Instant::now() < deadline {
            events.extend(mgr.poll());
            if !mgr.is_busy() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        handle.join().expect("server thread");

        assert!(!mgr.is_busy());
        assert!(woken.load(Ordering::SeqCst));
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            UpdateEvent::UpdateAvailable { info, manual: true }
                if info.latest_version == Version::new(99, 1, 0)
        ));
        assert!(mgr.available_info().is_some());
    }

    #[test]
    fn check_dir_writable_and_error_display() {
        let writable = tempfile::tempdir().expect("tempdir");
        check_dir_writable(writable.path()).expect("writable dir must pass");

        let perm_err = UpdateError::PermissionDenied {
            dir: PathBuf::from("/opt/forma"),
            detail: "denied".to_owned(),
        };
        assert!(perm_err.is_permission_denied());
        assert!(perm_err.to_string().contains("/opt/forma"));
        assert!(!UpdateError::Cancelled.is_permission_denied());
        assert!(!UpdateError::NoManifestUrl.to_string().is_empty());
    }

    #[test]
    fn format_bytes_and_progress_fraction() {
        assert_eq!(format_bytes(512), "512 Б");
        assert_eq!(format_bytes(512 * 1024), "512 КБ");
        assert_eq!(format_bytes((18.4 * 1024.0 * 1024.0) as u64), "18.4 МБ");

        assert_eq!(
            DownloadProgress {
                downloaded_bytes: 50,
                total_bytes: Some(200),
            }
            .fraction(),
            Some(0.25)
        );
        assert_eq!(
            DownloadProgress {
                downloaded_bytes: 50,
                total_bytes: Some(0),
            }
            .fraction(),
            None
        );
        assert_eq!(
            DownloadProgress {
                downloaded_bytes: 300,
                total_bytes: Some(200),
            }
            .fraction(),
            Some(1.0)
        );
    }

    #[cfg(unix)]
    #[test]
    fn strip_linux_deleted_suffix_recovers_existing_binary_path_and_non_utf8() {
        use std::ffi::OsString;
        use std::os::unix::ffi::{OsStrExt, OsStringExt};

        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        let deleted = PathBuf::from(format!("{} (deleted)", tmp.path().display()));
        assert_eq!(strip_linux_deleted_suffix(deleted), tmp.path());

        // Проверяем корректную работу с не-UTF-8 именем файла.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut raw_name = dir.path().as_os_str().as_bytes().to_vec();
        raw_name.extend_from_slice(b"/bin-\xFF\xFE");
        let non_utf8_path = PathBuf::from(OsString::from_vec(raw_name.clone()));
        std::fs::write(&non_utf8_path, b"elf").expect("write non-utf8");

        raw_name.extend_from_slice(b" (deleted)");
        let non_utf8_deleted = PathBuf::from(OsString::from_vec(raw_name));
        assert_eq!(strip_linux_deleted_suffix(non_utf8_deleted), non_utf8_path);
    }
}
