//! Релизная автоматизация `forma-veridica`: упаковка артефактов и публикация на GitHub Releases.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Display;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Args, Parser, Subcommand};
use semver::Version;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tempfile::{NamedTempFile, TempDir};
use time::{OffsetDateTime, PrimitiveDateTime, format_description::well_known::Rfc3339};
use url::{Host, Url};
use zip::{CompressionMethod, write::SimpleFileOptions};

type BoxResult<T> = Result<T, String>;

const BIN_NAME: &str = "forma-veridica";
const DEFAULT_TARGET: &str = "x86_64-pc-windows-msvc";
const DEFAULT_REPO: &str = "watermelon0guy/forma-veridica";
const GITHUB_HOST: &str = "github.com";
const LICENSE_FILE: &str = "FFMPEG-LICENSE.txt";
const MANIFEST_FILE: &str = "manifest.json";
const CHECKSUMS_FILE: &str = "SHA256SUMS.txt";

trait Ctx<T> {
    fn ctx(self, msg: impl Display) -> BoxResult<T>;
}

impl<T, E: Display> Ctx<T> for Result<T, E> {
    fn ctx(self, msg: impl Display) -> BoxResult<T> {
        self.map_err(|e| format!("{msg}: {e}"))
    }
}

#[derive(Parser)]
#[command(name = "xtask", about = "Упаковка и публикация релизов Forma Veridica")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Упаковать собранный бинарь в релизные артефакты (хостинг-агностично)
    Package(PackageArgs),
    /// Собрать, упаковать и опубликовать релиз на GitHub Releases через gh
    Release(ReleaseArgs),
}

#[derive(Args)]
struct PackageArgs {
    #[arg(long, help = "Бинарь (по умолчанию <repo>/result/forma-veridica.exe)")]
    binary: Option<PathBuf>,
    #[arg(long, default_value = DEFAULT_TARGET, help = "Целевой triple")]
    target: String,
    #[arg(long, help = "Версия без 'v' (по умолчанию из app/Cargo.toml)")]
    version: Option<String>,
    #[arg(long, help = "Каталог вывода (по умолчанию <repo>/dist/v<ver>)")]
    out_dir: Option<PathBuf>,
    #[arg(long, help = "Базовый URL артефактов для manifest.json")]
    base_url: Option<String>,
    #[arg(long, help = "URL страницы релиза для manifest.json")]
    release_url: Option<String>,
    #[arg(
        long,
        conflicts_with = "notes_file",
        help = "Заметки для manifest.json"
    )]
    notes: Option<String>,
    #[arg(
        long,
        conflicts_with = "notes",
        help = "Файл заметок для manifest.json"
    )]
    notes_file: Option<PathBuf>,
    #[arg(long, help = "Без zstd-сжатия (compression: none)")]
    no_compress: bool,
    #[arg(long, help = "Не создавать portable .zip")]
    no_zip: bool,
}

#[derive(Args)]
struct ReleaseArgs {
    #[arg(long, help = "Версия без 'v' (по умолчанию из app/Cargo.toml)")]
    version: Option<String>,
    #[arg(long, default_value = DEFAULT_REPO, help = "Репозиторий GitHub (owner/name)")]
    repo: String,
    #[arg(
        long,
        conflicts_with = "skip_build",
        help = "Готовый бинарь вместо nix build"
    )]
    binary: Option<PathBuf>,
    #[arg(
        long,
        conflicts_with = "binary",
        help = "Взять <repo>/result/forma-veridica.exe"
    )]
    skip_build: bool,
    #[arg(long, help = "Каталог вывода (по умолчанию <repo>/dist/v<ver>)")]
    out_dir: Option<PathBuf>,
    #[arg(long, help = "Путь к CHANGELOG.md (по умолчанию <repo>/CHANGELOG.md)")]
    changelog: Option<PathBuf>,
    #[arg(long, help = "Не создавать portable .zip")]
    no_zip: bool,
    #[arg(long, help = "Создать черновик вместо немедленной публикации")]
    draft: bool,
    #[arg(long, help = "Пометить как prerelease (авто для pre-release SemVer)")]
    prerelease: bool,
    #[arg(long, help = "Разрешить незакоммиченные изменения в git")]
    allow_dirty: bool,
    #[arg(long, help = "Проверить и упаковать без отправки в GitHub")]
    dry_run: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChangelogNotes {
    full_markdown: String,
    ru_for_manifest: String,
}

struct PackageOpts {
    binary: PathBuf,
    target: String,
    version: Version,
    out_dir: PathBuf,
    base_url: Option<String>,
    release_url: Option<String>,
    notes: Option<String>,
    no_compress: bool,
    no_zip: bool,
}

struct PackagedRelease {
    out_dir: PathBuf,
    files: Vec<PathBuf>,
}

fn main() -> ExitCode {
    if let Err(err) = run() {
        eprintln!("Ошибка: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run() -> BoxResult<()> {
    let root = repo_root()?;
    match Cli::parse().command {
        Cmd::Package(a) => {
            let version = resolve_version(&root, a.version)?;
            let raw_notes = match (a.notes, a.notes_file) {
                (Some(s), _) => Some(s),
                (_, Some(p)) => {
                    Some(fs::read_to_string(&p).ctx(format!("чтение {}", p.display()))?)
                }
                (None, None) => None,
            };
            package_release(&PackageOpts {
                binary: a
                    .binary
                    .unwrap_or_else(|| root.join("result").join(format!("{BIN_NAME}.exe"))),
                target: a.target,
                out_dir: a
                    .out_dir
                    .unwrap_or_else(|| root.join("dist").join(format!("v{version}"))),
                version,
                base_url: a.base_url,
                release_url: a.release_url,
                notes: raw_notes
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty()),
                no_compress: a.no_compress,
                no_zip: a.no_zip,
            })?;
            Ok(())
        }
        Cmd::Release(a) => run_release(&root, a),
    }
}

fn repo_root() -> BoxResult<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "Не удалось определить корень репозитория".to_owned())
}

fn read_app_version(root: &Path) -> BoxResult<Version> {
    let path = root.join("app/Cargo.toml");
    let text = fs::read_to_string(&path).ctx(format!("чтение {}", path.display()))?;
    let doc: toml::Value = toml::from_str(&text).ctx(format!("разбор {}", path.display()))?;
    let raw = doc
        .get("package")
        .and_then(|p| p.get("version"))
        .and_then(toml::Value::as_str)
        .ok_or_else(|| format!("Поле package.version не найдено в {}", path.display()))?;
    parse_version(raw)
}

fn resolve_version(root: &Path, explicit: Option<String>) -> BoxResult<Version> {
    match explicit {
        Some(v) => parse_version(&v),
        None => read_app_version(root),
    }
}

fn parse_version(raw: &str) -> BoxResult<Version> {
    if raw.starts_with(['v', 'V']) {
        return Err(format!("Версия '{raw}' не должна начинаться с 'v'"));
    }
    Version::parse(raw).ctx(format!("некорректная SemVer-версия '{raw}'"))
}

fn validate_release_version(version: &Version, cargo_version: Option<&Version>) -> BoxResult<()> {
    if !version.build.is_empty() {
        return Err(format!(
            "Версия '{version}' содержит build-метаданные (+{}): GitHub Releases переписывает '+' на '.' в именах ассетов, а SemVer игнорирует '+build' при сравнении версий",
            version.build
        ));
    }
    if let Some(cargo_ver) = cargo_version
        && version != cargo_ver
    {
        return Err(format!(
            "Версия релиза ({version}) не совпадает с app/Cargo.toml ({cargo_ver}): в бинаре зашита версия {cargo_ver}, несовпадение сломает самообновление"
        ));
    }
    Ok(())
}

fn is_safe_ident(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(['-', '.'])
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn validate_target(target: &str) -> BoxResult<()> {
    is_safe_ident(target)
        .then_some(())
        .ok_or_else(|| format!("Недопустимый target: '{target}'"))
}

fn validate_repo(repo: &str) -> BoxResult<()> {
    let mut parts = repo.split('/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(o), Some(n), None) if is_safe_ident(o) && is_safe_ident(n) => Ok(()),
        _ => Err(format!(
            "Репозиторий '{repo}' должен иметь формат owner/name"
        )),
    }
}

fn validate_url(raw: &str, is_base: bool) -> BoxResult<String> {
    if raw.is_empty() || raw.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(format!("Недопустимые символы или пустой URL: '{raw}'"));
    }
    let parsed = Url::parse(raw).ctx(format!("некорректный URL '{raw}'"))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("URL не должен содержать учётные данные (username/password)".to_owned());
    }
    let loopback = match parsed.host() {
        Some(Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => return Err(format!("URL без хоста: '{raw}'")),
    };
    if parsed.scheme() != "https" && !(parsed.scheme() == "http" && loopback) {
        return Err(format!("Требуется HTTPS (или loopback HTTP): '{raw}'"));
    }
    if is_base && (parsed.query().is_some() || parsed.fragment().is_some()) {
        return Err(format!(
            "base_url не должен содержать query/fragment: '{raw}'"
        ));
    }
    Ok(parsed.into())
}

/// Вырезает строки между заголовком `start` и следующим `stop`, игнорируя fenced code blocks.
fn scan_section<'a>(
    lines: impl Iterator<Item = &'a str>,
    start: impl Fn(&str) -> bool,
    stop: impl Fn(&str) -> bool,
) -> Option<Vec<&'a str>> {
    let (mut fence, mut acc): (Option<(u8, usize)>, Option<Vec<&'a str>>) = (None, None);
    for line in lines {
        let was_in = fence.is_some();
        let tr = line.trim_start_matches(' ');
        if line.len() - tr.len() <= 3
            && let Some(&ch) = tr.as_bytes().first().filter(|b| matches!(b, b'`' | b'~'))
        {
            let n = tr.bytes().take_while(|&b| b == ch).count();
            if n >= 3 {
                match fence {
                    None if ch != b'`' || !tr[n..].contains('`') => fence = Some((ch, n)),
                    Some((c, m)) if c == ch && n >= m && tr[n..].trim().is_empty() => fence = None,
                    _ => {}
                }
            }
        }
        let in_fence = was_in || fence.is_some();
        if let Some(buf) = acc.as_mut() {
            if !in_fence && stop(line) {
                break;
            }
            buf.push(line);
        } else if !in_fence && start(line) {
            acc = Some(Vec::new());
        }
    }
    acc
}

fn extract_changelog_notes(text: &str, version: &str) -> BoxResult<ChangelogNotes> {
    let prefix = format!("## [{version}]");
    let lines = scan_section(
        text.lines(),
        |l| {
            l.strip_prefix(&prefix)
                .is_some_and(|r| r.is_empty() || r.starts_with(char::is_whitespace))
        },
        |l| l.starts_with("## "),
    )
    .ok_or_else(|| format!("Версия [{version}] не найдена в CHANGELOG.md"))?;
    let full_markdown = lines.join("\n").trim().to_owned();
    if full_markdown.is_empty() {
        return Err(format!("Секция версии [{version}] в CHANGELOG.md пуста"));
    }

    // В manifest.json идёт русская подсекция; если её нет - fallback, если она пуста - ошибка.
    let ru_for_manifest = match scan_section(
        lines.iter().copied(),
        |l| l.trim() == "### Русский",
        |l| l.trim_start().starts_with("### "),
    ) {
        None => full_markdown.clone(),
        Some(ru_lines) => {
            let ru = ru_lines.join("\n").trim().to_owned();
            if ru.is_empty() {
                return Err(format!(
                    "Подсекция '### Русский' для версии [{version}] в CHANGELOG.md пуста"
                ));
            }
            ru
        }
    };
    Ok(ChangelogNotes {
        full_markdown,
        ru_for_manifest,
    })
}

fn package_release(opts: &PackageOpts) -> BoxResult<PackagedRelease> {
    validate_target(&opts.target)?;
    let base_url = opts
        .base_url
        .as_deref()
        .map(|u| validate_url(u, true))
        .transpose()?;
    let release_url = opts
        .release_url
        .as_deref()
        .map(|u| validate_url(u, false))
        .transpose()?;

    let meta = fs::metadata(&opts.binary).ctx(format!("бинарь {}", opts.binary.display()))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!(
            "Бинарь {} должен быть непустым файлом",
            opts.binary.display()
        ));
    }
    fs::create_dir_all(&opts.out_dir).ctx(format!("создание {}", opts.out_dir.display()))?;
    let out_dir =
        fs::canonicalize(&opts.out_dir).ctx(format!("канонизация {}", opts.out_dir.display()))?;

    let is_win = opts.target.to_ascii_lowercase().contains("windows");
    let raw_name = if is_win {
        format!("{BIN_NAME}-{}.exe", opts.target)
    } else {
        format!("{BIN_NAME}-{}", opts.target)
    };
    let (asset_name, peer_name) = if opts.no_compress {
        (raw_name.clone(), format!("{raw_name}.zst"))
    } else {
        (format!("{raw_name}.zst"), raw_name)
    };
    let (asset_path, peer_path) = (out_dir.join(&asset_name), out_dir.join(&peer_name));

    if opts.no_compress {
        copy_atomic(
            &opts.binary,
            &asset_path,
            if is_win { 0o644 } else { 0o755 },
        )?;
    } else {
        compress_zstd(&opts.binary, &asset_path)?;
    }
    if peer_path.exists() && !is_same_file(&peer_path, &opts.binary) {
        fs::remove_file(&peer_path).ctx(format!("удаление {}", peer_path.display()))?;
    }

    let (asset_sha, asset_size) = sha256_file(&asset_path)?;
    let mut sums = BTreeMap::from([(asset_name.clone(), asset_sha.clone())]);

    let lic_src = opts
        .binary
        .parent()
        .map(|p| p.join(LICENSE_FILE))
        .filter(|p| p.is_file());
    if let Some(ref src) = lic_src {
        let dst = out_dir.join(LICENSE_FILE);
        copy_atomic(src, &dst, 0o644)?;
        sums.insert(LICENSE_FILE.to_owned(), sha256_file(&dst)?.0);
    }

    let now = OffsetDateTime::now_utc();
    let zip_info = if opts.no_zip {
        None
    } else {
        let zip_name = format!("{BIN_NAME}-v{}-{}.zip", opts.version, opts.target);
        let zip_bin = if is_win {
            format!("{BIN_NAME}.exe")
        } else {
            BIN_NAME.to_owned()
        };
        let zip_path = out_dir.join(&zip_name);
        create_portable_zip(&zip_path, &opts.binary, &zip_bin, lic_src.as_deref(), now)?;
        let (zip_sha, zip_size) = sha256_file(&zip_path)?;
        sums.insert(zip_name.clone(), zip_sha);
        Some((zip_name, zip_size))
    };

    // Формируем manifest.json (совместимо с app/src/updater.rs; .zip сюда не попадает).
    let asset_url = base_url.map_or_else(
        || asset_name.clone(),
        |b| format!("{}/{asset_name}", b.trim_end_matches('/')),
    );
    let published_at = now
        .replace_nanosecond(0)
        .ctx("время UTC")?
        .format(&Rfc3339)
        .ctx("RFC3339")?;
    let mut m = Map::new();
    m.insert("version".into(), json!(opts.version.to_string()));
    if let Some(ref n) = opts.notes {
        m.insert("notes".into(), json!(n));
    }
    if let Some(ref u) = release_url {
        m.insert("release_url".into(), json!(u));
    }
    m.insert("published_at".into(), json!(published_at));
    m.insert(
        "targets".into(),
        json!({
            &opts.target: {
                "url": asset_url,
                "sha256": &asset_sha,
                "size": asset_size,
                "compression": if opts.no_compress { "none" } else { "zstd" },
            }
        }),
    );
    let manifest_path = out_dir.join(MANIFEST_FILE);
    let json_text = format!(
        "{}\n",
        serde_json::to_string_pretty(&Value::Object(m)).ctx("manifest.json")?
    );
    write_atomic(&manifest_path, json_text.as_bytes(), 0o644)?;
    sums.insert(MANIFEST_FILE.to_owned(), sha256_file(&manifest_path)?.0);

    let sums_body: String = sums.iter().map(|(n, h)| format!("{h}  {n}\n")).collect();
    write_atomic(&out_dir.join(CHECKSUMS_FILE), sums_body.as_bytes(), 0o644)?;

    let mut files: Vec<PathBuf> = sums.keys().map(|n| out_dir.join(n)).collect();
    files.push(out_dir.join(CHECKSUMS_FILE));
    files.sort();

    println!(
        "Упакован v{} ({}) -> {}",
        opts.version,
        opts.target,
        out_dir.display()
    );
    if opts.no_compress {
        println!(
            "  Артефакт: {asset_name} ({}, без сжатия)",
            format_size(asset_size)
        );
    } else {
        let pct = (asset_size as f64 / meta.len() as f64) * 100.0;
        println!(
            "  Артефакт: {asset_name} ({} -> {}, {pct:.1}%)",
            format_size(meta.len()),
            format_size(asset_size)
        );
    }
    println!("  SHA-256:  {asset_sha}");
    if let Some((name, size)) = zip_info {
        println!("  ZIP:      {name} ({})", format_size(size));
    }
    Ok(PackagedRelease { out_dir, files })
}

fn run_release(root: &Path, args: ReleaseArgs) -> BoxResult<()> {
    let version = resolve_version(root, args.version)?;
    let cargo_ver = if args.binary.is_none() {
        Some(read_app_version(root)?)
    } else {
        None
    };
    validate_release_version(&version, cargo_ver.as_ref())?;
    validate_repo(&args.repo)?;
    let tag = format!("v{version}");

    // 1. Заметки из CHANGELOG.md проверяем до сборки и обращений к GitHub.
    let cl_path = args.changelog.unwrap_or_else(|| root.join("CHANGELOG.md"));
    let cl_text = fs::read_to_string(&cl_path).ctx(format!("чтение {}", cl_path.display()))?;
    let notes = extract_changelog_notes(&cl_text, &version.to_string())?;

    // 2. Статус git и коммит HEAD.
    if !args.allow_dirty {
        let (ok, out, err) = run_captured("git", &["status", "--porcelain"], Some(root))?;
        if !ok {
            return Err(format!("Ошибка git status: {}", err.trim()));
        }
        if !out.trim().is_empty() {
            return Err(
                "Рабочее дерево git содержит незакоммиченные изменения (передайте --allow-dirty)"
                    .to_owned(),
            );
        }
    }
    let (ok, head_out, head_err) =
        run_captured("git", &["rev-parse", "--verify", "HEAD"], Some(root))?;
    if !ok {
        return Err(format!(
            "Не удалось определить текущий коммит HEAD: {}",
            head_err.trim()
        ));
    }
    let sha = head_out.trim().to_owned();

    // 3. Предохранители GitHub (только при реальной публикации).
    if !args.dry_run {
        ensure_github_ready(Path::new("gh"), &args.repo, &tag, &sha)?;
    }

    // 4. Сборка Nix либо готовый бинарь.
    let mut _nix_tmp: Option<TempDir> = None;
    let binary = if let Some(b) = args.binary {
        b
    } else if args.skip_build {
        root.join("result").join(format!("{BIN_NAME}.exe"))
    } else {
        let (tmp, b) = build_windows_nix(root, &args.repo)?;
        _nix_tmp = Some(tmp);
        b
    };

    // 5. Упаковка (в manifest.json идёт русская подсекция).
    let packaged = package_release(&PackageOpts {
        binary,
        target: DEFAULT_TARGET.to_owned(),
        version: version.clone(),
        out_dir: args.out_dir.unwrap_or_else(|| root.join("dist").join(&tag)),
        base_url: Some(format!(
            "https://{GITHUB_HOST}/{}/releases/download/{tag}",
            args.repo
        )),
        release_url: Some(format!(
            "https://{GITHUB_HOST}/{}/releases/tag/{tag}",
            args.repo
        )),
        notes: Some(notes.ru_for_manifest.clone()),
        no_compress: false,
        no_zip: args.no_zip,
    })?;

    let is_pre = args.prerelease || !version.pre.is_empty();
    let mode = match (args.draft, is_pre) {
        (true, true) => "draft + prerelease",
        (true, false) => "draft",
        (false, true) => "publish + prerelease",
        (false, false) => "publish",
    };
    println!("\nРелиз {tag} ({}) @ {sha} [{mode}]", args.repo);
    for p in &packaged.files {
        let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        println!(
            "  - {} ({})",
            p.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            format_size(sz)
        );
    }

    if args.dry_run {
        let preview = build_gh_release_args(
            &tag,
            &args.repo,
            &sha,
            Path::new("<notes-tmp-file>"),
            args.draft,
            is_pre,
            &packaged.files,
        )?;
        println!(
            "\n[dry-run] Команда публикации:\n  cd {} && gh {}",
            shell_quote(&packaged.out_dir.to_string_lossy()),
            format_shell_args(&preview)
        );
        for (label, text) in [
            ("GitHub Release", &notes.full_markdown),
            ("manifest.json", &notes.ru_for_manifest),
        ] {
            println!("\n[dry-run] Заметки для {label} (первые строки):");
            let mut it = text.lines();
            for line in it.by_ref().take(6) {
                println!("  {line}");
            }
            if it.next().is_some() {
                println!("  ...");
            }
        }
        return Ok(());
    }

    let mut notes_tmp = NamedTempFile::new().ctx("временный файл заметок")?;
    notes_tmp
        .write_all(notes.full_markdown.as_bytes())
        .and_then(|()| notes_tmp.flush())
        .ctx("запись заметок")?;
    let notes_path = fs::canonicalize(notes_tmp.path()).ctx("путь временного файла заметок")?;
    let gh_args = build_gh_release_args(
        &tag,
        &args.repo,
        &sha,
        &notes_path,
        args.draft,
        is_pre,
        &packaged.files,
    )?;
    let st = Command::new("gh")
        .current_dir(&packaged.out_dir)
        .args(&gh_args)
        .status()
        .ctx("запуск gh release create")?;
    if !st.success() {
        return Err(format!("gh release create завершился с ошибкой ({st})"));
    }
    Ok(())
}

fn build_flake_ref(root: &Path) -> BoxResult<String> {
    let file_url = Url::from_file_path(root)
        .map_err(|()| format!("Не удалось построить file:// URL для {}", root.display()))?;
    Ok(format!("git+{file_url}"))
}

fn build_windows_nix(root: &Path, repo: &str) -> BoxResult<(TempDir, PathBuf)> {
    let expected = format!("https://{GITHUB_HOST}/{repo}/releases/latest/download/manifest.json");
    let flake_ref = build_flake_ref(root)?;
    let attr = format!("{flake_ref}#windows");
    let (ok, out, err) = run_captured(
        "nix",
        &[
            "eval",
            "--raw",
            &attr,
            "--apply",
            r#"p: p.FORMA_VERIDICA_UPDATE_URL or """#,
        ],
        None,
    )?;
    if !ok {
        return Err(format!("nix eval: {}", err.trim()));
    }

    let tmp = tempfile::tempdir().ctx("временный каталог для nix build")?;
    let link = tmp.path().join("result");
    let mut cmd = Command::new("nix");
    cmd.arg("build");
    if out.trim() == expected {
        cmd.arg("--out-link").arg(&link).arg(&attr);
    } else {
        cmd.args(["--impure", "--out-link"])
            .arg(&link)
            .args([
                "--expr",
                r#"(builtins.getFlake (builtins.getEnv "XTASK_FLAKE_REF")).packages.${builtins.currentSystem}.windows.overrideUpdateUrl (builtins.getEnv "XTASK_UPDATE_URL")"#,
            ])
            .env("XTASK_FLAKE_REF", &flake_ref)
            .env("XTASK_UPDATE_URL", &expected);
    }
    let st = cmd.status().ctx("запуск nix build")?;
    if !st.success() {
        return Err(format!("nix build завершился с ошибкой ({st})"));
    }
    Ok((tmp, link.join(format!("{BIN_NAME}.exe"))))
}

fn ensure_github_ready(gh: &Path, repo: &str, tag: &str, sha: &str) -> BoxResult<()> {
    let (ok, _, err) = run_captured(gh, &["auth", "status", "--hostname", GITHUB_HOST], None)?;
    if !ok {
        return Err(format!(
            "gh не авторизован (выполните `gh auth login`): {}",
            err.trim()
        ));
    }
    let (ok, out, err) = run_captured(
        gh,
        &[
            "api",
            "--hostname",
            GITHUB_HOST,
            &format!("repos/{repo}/commits/{sha}"),
            "--jq",
            ".sha",
        ],
        None,
    )?;
    check_commit_response(repo, sha, ok, &out, &err)?;

    let qualified_repo = format!("{GITHUB_HOST}/{repo}");
    let (ok, _, err) = run_captured(
        gh,
        &["release", "view", tag, "--repo", &qualified_repo],
        None,
    )?;
    check_release_view_response(repo, tag, ok, &err)?;

    let (ok, out, err) = run_captured(
        gh,
        &[
            "api",
            "--hostname",
            GITHUB_HOST,
            "-i",
            &format!("repos/{repo}/git/ref/tags/{tag}"),
        ],
        None,
    )?;
    check_tag_ref_response(repo, tag, ok, &out, &err)
}

fn check_commit_response(
    repo: &str,
    sha: &str,
    ok: bool,
    stdout: &str,
    stderr: &str,
) -> BoxResult<()> {
    if ok {
        return stdout
            .trim()
            .eq_ignore_ascii_case(sha)
            .then_some(())
            .ok_or_else(|| {
                format!(
                    "Неожиданный ответ GitHub для коммита {sha}: '{}'",
                    stdout.trim()
                )
            });
    }
    if stderr.contains("HTTP 404")
        || stderr.contains("HTTP 422")
        || stdout.contains("\"status\":\"404\"")
        || stdout.contains("\"status\":\"422\"")
    {
        return Err(format!(
            "Коммит {sha} не найден на GitHub ({repo}) - сначала выполните `git push`"
        ));
    }
    Err(format!(
        "Ошибка проверки коммита {sha} на GitHub ({repo}): {}",
        stderr.trim()
    ))
}

fn check_release_view_response(repo: &str, tag: &str, ok: bool, stderr: &str) -> BoxResult<()> {
    if ok {
        return Err(format!("Релиз {tag} уже существует в {repo}"));
    }
    if stderr.to_ascii_lowercase().contains("release not found") {
        return Ok(());
    }
    Err(format!(
        "Ошибка проверки релиза {tag} в {repo}: {}",
        stderr.trim()
    ))
}

fn check_tag_ref_response(
    repo: &str,
    tag: &str,
    ok: bool,
    stdout: &str,
    stderr: &str,
) -> BoxResult<()> {
    let status = stdout.lines().next().and_then(|l| {
        let mut p = l.split_whitespace();
        p.next()?.starts_with("HTTP/").then_some(())?;
        p.next()?.parse::<u16>().ok()
    });
    match status {
        Some(404) => Ok(()),
        Some(200) if ok => {
            let body = stdout
                .split_once("\r\n\r\n")
                .or_else(|| stdout.split_once("\n\n"))
                .map(|(_, b)| b)
                .ok_or_else(|| "Пустое тело ответа git/ref".to_owned())?;
            let json: Value = serde_json::from_str(body).ctx("разбор JSON от git/ref")?;
            let exact = format!("refs/tags/{tag}");
            let exists = match &json {
                Value::Object(m) => m.get("ref").and_then(Value::as_str) == Some(exact.as_str()),
                Value::Array(arr) => arr
                    .iter()
                    .any(|x| x.get("ref").and_then(Value::as_str) == Some(exact.as_str())),
                _ => return Err("Неожиданный JSON от git/ref".to_owned()),
            };
            if exists {
                Err(format!("Тег {tag} уже существует в {repo}"))
            } else {
                Ok(())
            }
        }
        Some(code) => Err(format!(
            "Неожиданный HTTP {code} при проверке тега {tag} в {repo}: {}",
            stderr.trim()
        )),
        None => Err(format!(
            "Не удалось разобрать ответ git/ref для {tag} в {repo}: {}",
            stderr.trim()
        )),
    }
}

fn build_gh_release_args(
    tag: &str,
    repo: &str,
    sha: &str,
    notes_file: &Path,
    draft: bool,
    prerelease: bool,
    assets: &[PathBuf],
) -> BoxResult<Vec<OsString>> {
    let mut args: Vec<OsString> = vec![
        "release".into(),
        "create".into(),
        tag.into(),
        "--repo".into(),
        format!("{GITHUB_HOST}/{repo}").into(),
        "--target".into(),
        sha.into(),
        "--title".into(),
        format!("Forma Veridica {tag}").into(),
        "--notes-file".into(),
        notes_file.as_os_str().to_os_string(),
    ];
    if draft {
        args.push("--draft".into());
    }
    if prerelease {
        args.push("--prerelease".into());
    }
    args.push("--".into());
    for asset in assets {
        let name = asset
            .file_name()
            .ok_or_else(|| format!("Некорректный путь артефакта: {}", asset.display()))?;
        args.push(name.to_os_string());
    }
    Ok(args)
}

fn run_captured<P: AsRef<std::ffi::OsStr>>(
    prog: P,
    args: &[&str],
    cwd: Option<&Path>,
) -> BoxResult<(bool, String, String)> {
    let mut cmd = Command::new(&prog);
    cmd.args(args);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd
        .output()
        .ctx(format!("запуск {}", Path::new(prog.as_ref()).display()))?;
    Ok((
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

fn compress_zstd(src: &Path, dest: &Path) -> BoxResult<()> {
    let dir = dest
        .parent()
        .ok_or_else(|| format!("Некорректный путь: {}", dest.display()))?;
    let tmp = NamedTempFile::new_in(dir)
        .ctx("временный файл zstd")?
        .into_temp_path();
    let out = Command::new("zstd")
        .args(["-19", "-T0", "--force", "--quiet", "-o"])
        .arg(&tmp)
        .arg("--")
        .arg(src)
        .output()
        .ctx("запуск zstd")?;
    if !out.status.success() {
        return Err(format!(
            "zstd ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    set_mode(&tmp, 0o644)?;
    tmp.persist(dest)
        .map_err(|e| format!("сохранение {}: {}", dest.display(), e.error))?;
    Ok(())
}

fn create_portable_zip(
    dest: &Path,
    binary: &Path,
    zip_bin: &str,
    license: Option<&Path>,
    now: OffsetDateTime,
) -> BoxResult<()> {
    let mtime = zip::DateTime::try_from(PrimitiveDateTime::new(now.date(), now.time()))
        .ctx("дата для ZIP")?;
    let base = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .compression_level(Some(9))
        .last_modified_time(mtime);
    write_atomic_with(dest, 0o644, |tmp| {
        let mut zw = zip::ZipWriter::new(tmp);
        let mut add = |name: &str, src: &Path, mode: u32| -> BoxResult<()> {
            zw.start_file(name, base.unix_permissions(mode))
                .ctx(format!("ZIP {name}"))?;
            io::copy(
                &mut File::open(src).ctx(format!("открытие {}", src.display()))?,
                &mut zw,
            )
            .ctx(format!("запись {name}"))?;
            Ok(())
        };
        add(zip_bin, binary, 0o755)?;
        if let Some(lic) = license {
            add(LICENSE_FILE, lic, 0o644)?;
        }
        zw.finish().ctx("финализация ZIP")
    })
}

fn set_mode(path: &Path, mode: u32) -> BoxResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))
            .ctx(format!("права {:o}", mode))?;
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
    Ok(())
}

fn write_atomic_with(
    dest: &Path,
    mode: u32,
    f: impl FnOnce(NamedTempFile) -> BoxResult<NamedTempFile>,
) -> BoxResult<()> {
    let dir = dest
        .parent()
        .ok_or_else(|| format!("Некорректный путь: {}", dest.display()))?;
    let mut tmp =
        f(NamedTempFile::new_in(dir).ctx(format!("временный файл в {}", dir.display()))?)?;
    tmp.flush()
        .ctx(format!("сброс буфера {}", dest.display()))?;
    set_mode(tmp.path(), mode)?;
    tmp.persist(dest)
        .map_err(|e| format!("сохранение {}: {}", dest.display(), e.error))?;
    Ok(())
}

fn write_atomic(dest: &Path, bytes: &[u8], mode: u32) -> BoxResult<()> {
    write_atomic_with(dest, mode, |mut t| {
        t.write_all(bytes)
            .ctx(format!("запись {}", dest.display()))?;
        Ok(t)
    })
}

fn copy_atomic(src: &Path, dest: &Path, mode: u32) -> BoxResult<()> {
    write_atomic_with(dest, mode, |mut t| {
        io::copy(
            &mut File::open(src).ctx(format!("открытие {}", src.display()))?,
            &mut t,
        )
        .ctx(format!("копирование {}", src.display()))?;
        Ok(t)
    })
}

fn sha256_file(path: &Path) -> BoxResult<(String, u64)> {
    let mut f = File::open(path).ctx(format!("открытие {}", path.display()))?;
    let (mut hasher, mut buf, mut total) = (Sha256::new(), [0u8; 64 * 1024], 0u64);
    loop {
        let n = f.read(&mut buf).ctx(format!("чтение {}", path.display()))?;
        if n == 0 {
            return Ok((hex::encode(hasher.finalize()), total));
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
}

fn is_same_file(a: &Path, b: &Path) -> bool {
    matches!((fs::canonicalize(a), fs::canonicalize(b)), (Ok(x), Ok(y)) if x == y)
}

fn format_size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1_048_576.0 {
        format!("{:.1} МиБ", b / 1_048_576.0)
    } else if b >= 1024.0 {
        format!("{:.1} КиБ", b / 1024.0)
    } else {
        format!("{bytes} Б")
    }
}

fn shell_quote(s: &str) -> String {
    let safe = !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':' | b'=' | b'+')
        });
    if safe {
        s.to_owned()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn format_shell_args(args: &[OsString]) -> String {
    args.iter()
        .map(|a| shell_quote(&a.to_string_lossy()))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changelog_splits_ru_and_full_with_fenced_headers() {
        let md = "\
# Changelog

## [0.2.0] - 2026-12-31

### Русский

#### Добавлено
- Новая функция
```markdown
## [0.1.0] - заголовок внутри блока кода
### English
```
- Продолжение

#### Исправлено
- Баг

  ### English

#### Added
- New feature

## [0.1.0] - 2026-01-01
- Старое
";
        let notes = extract_changelog_notes(md, "0.2.0").unwrap();
        assert!(notes.full_markdown.starts_with("### Русский"));
        assert!(notes.full_markdown.contains("### English"));
        assert!(
            notes
                .full_markdown
                .contains("## [0.1.0] - заголовок внутри блока кода")
        );
        assert!(!notes.full_markdown.contains("- Старое"));

        assert!(!notes.ru_for_manifest.contains("### Русский"));
        assert!(!notes.ru_for_manifest.contains("- New feature"));
        assert!(notes.ru_for_manifest.starts_with("#### Добавлено"));
        assert!(notes.ru_for_manifest.contains("#### Исправлено"));
        assert!(notes.ru_for_manifest.contains("- Продолжение"));
    }

    #[test]
    fn changelog_fallback_empty_ru_and_indented_code_block() {
        let no_ru = "## [0.3.0] - 2027-01-01\n\n- Single language note\n";
        let notes = extract_changelog_notes(no_ru, "0.3.0").unwrap();
        assert_eq!(notes.ru_for_manifest, "- Single language note");
        assert_eq!(notes.full_markdown, notes.ru_for_manifest);

        // Пустая подсекция `### Русский` должна возвращать ошибку, а не fallback.
        let empty_ru = "## [0.3.0] - 2027-01-01\n\n### Русский\n\n### English\n- English only\n";
        let err = extract_changelog_notes(empty_ru, "0.3.0").unwrap_err();
        assert!(err.contains("### Русский"));

        // Отступ >= 4 пробелов - indented code block, а не fence, поэтому `## [0.1.0]` закрывает секцию.
        let indented = "\
## [0.2.0] - 2026-12-31

### Русский
    ```
- Текст

### English
- Text

## [0.1.0] - 2026-01-01
- Старое
";
        let parsed = extract_changelog_notes(indented, "0.2.0").unwrap();
        assert!(!parsed.full_markdown.contains("- Старое"));
        assert!(!parsed.ru_for_manifest.contains("- Text"));

        assert!(extract_changelog_notes(no_ru, "0.2.0").is_err());
        let empty = "## [0.3.0] - 2027-01-01\n\n## [0.2.0] - 2026-12-31\n- ok\n";
        assert!(extract_changelog_notes(empty, "0.3.0").is_err());
    }

    #[test]
    fn changelog_parses_real_repo_file() {
        let root = repo_root().unwrap();
        let text = fs::read_to_string(root.join("CHANGELOG.md")).unwrap();
        let ver = read_app_version(&root).unwrap();
        let notes = extract_changelog_notes(&text, &ver.to_string()).unwrap();
        assert!(notes.full_markdown.contains("### Русский"));
        assert!(notes.full_markdown.contains("### English"));
        assert!(notes.ru_for_manifest.contains("#### Добавлено"));
        assert!(notes.ru_for_manifest.contains("#### Изменено"));
        assert!(notes.ru_for_manifest.contains("#### Исправлено"));
        assert!(!notes.ru_for_manifest.contains("### English"));
    }

    #[test]
    fn validators_and_flake_ref_encoding() {
        assert!(parse_version("0.2.0").is_ok());
        assert!(parse_version("0.2.0-rc.1").is_ok());
        assert!(parse_version("0.2.0+build1").is_ok());
        assert!(parse_version("v0.2.0").is_err());
        assert!(parse_version("V0.2.0").is_err());

        assert!(validate_repo("watermelon0guy/forma-veridica").is_ok());
        assert!(validate_repo("bad").is_err());
        assert!(validate_repo("a/b/c").is_err());
        assert!(validate_repo("../repo").is_err());
        assert!(validate_repo("-owner/repo").is_err());
        assert!(validate_repo("owner/.repo").is_err());

        assert!(validate_target("x86_64-pc-windows-msvc").is_ok());
        assert!(validate_target("..").is_err());
        assert!(validate_target("-target").is_err());
        assert!(validate_target(".target").is_err());
        assert!(validate_target("bad/target").is_err());

        assert!(validate_url("https://github.com/a/b/releases/download/v0.2.0", true).is_ok());
        assert!(validate_url("http://127.0.0.1:8080/dl", true).is_ok());
        assert!(validate_url("http://localhost:8080/dl", true).is_ok());
        assert!(validate_url("http://[::1]:8080/dl", true).is_ok());
        assert!(validate_url("http://example.com/dl", true).is_err());
        assert!(validate_url("https://user:pass@example.com/dl", false).is_err());
        assert!(validate_url("https://example.com/dl?x=1", true).is_err());
        assert!(validate_url("https://example.com/dl#frag", true).is_err());
        assert!(validate_url("https://example.com/dl?x=1", false).is_ok());
        assert!(validate_url("https://example.com/bad url", false).is_err());
        assert!(validate_url("https://example.com/\n", false).is_err());

        #[cfg(unix)]
        {
            assert_eq!(
                build_flake_ref(Path::new("/tmp/my repo/a#b?c%20d")).unwrap(),
                "git+file:///tmp/my%20repo/a%23b%3Fc%2520d"
            );
            assert!(build_flake_ref(Path::new("relative/path")).is_err());
        }
    }

    #[test]
    fn release_version_rejects_mismatch_and_build_metadata() {
        let v020 = parse_version("0.2.0").unwrap();
        let v021 = parse_version("0.2.1").unwrap();
        let v_build = parse_version("0.2.0+build1").unwrap();

        assert!(validate_release_version(&v020, Some(&v020)).is_ok());
        assert!(validate_release_version(&v021, None).is_ok());

        let err_mismatch = validate_release_version(&v021, Some(&v020)).unwrap_err();
        assert!(err_mismatch.contains("app/Cargo.toml"));

        let err_build = validate_release_version(&v_build, None).unwrap_err();
        assert!(err_build.contains("+build1"));

        // Проверяем также на входе в run_release до обращения к git/gh/nix.
        let root = repo_root().unwrap();
        let mismatch_err = run_release(
            &root,
            ReleaseArgs {
                version: Some("9.9.9".to_owned()),
                repo: DEFAULT_REPO.to_owned(),
                binary: None,
                skip_build: true,
                out_dir: None,
                changelog: None,
                no_zip: true,
                draft: false,
                prerelease: false,
                allow_dirty: true,
                dry_run: true,
            },
        )
        .unwrap_err();
        assert!(mismatch_err.contains("app/Cargo.toml"));

        let build_err = run_release(
            &root,
            ReleaseArgs {
                version: Some("0.2.0+build1".to_owned()),
                repo: DEFAULT_REPO.to_owned(),
                binary: Some(PathBuf::from("/nonexistent.exe")),
                skip_build: false,
                out_dir: None,
                changelog: None,
                no_zip: true,
                draft: false,
                prerelease: false,
                allow_dirty: true,
                dry_run: true,
            },
        )
        .unwrap_err();
        assert!(build_err.contains("+build1"));
    }

    #[test]
    fn package_zstd_zip_and_no_compress_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("src");
        let out_dir = tmp.path().join("out#hash");
        fs::create_dir_all(&src_dir).unwrap();

        let bin_bytes: Vec<u8> = (0..64 * 1024).map(|i| (i % 251) as u8).collect();
        let lic_bytes = b"LGPL v2.1 license text\n";
        let bin_path = src_dir.join("forma-veridica.exe");
        fs::write(&bin_path, &bin_bytes).unwrap();
        fs::write(src_dir.join(LICENSE_FILE), lic_bytes).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("unrelated.tmp"), b"ignore me").unwrap();

        let packaged = package_release(&PackageOpts {
            binary: bin_path.clone(),
            target: DEFAULT_TARGET.to_owned(),
            version: parse_version("0.2.0").unwrap(),
            out_dir: out_dir.clone(),
            base_url: Some("https://example.com/releases/v0.2.0".to_owned()),
            release_url: Some("https://example.com/tag/v0.2.0".to_owned()),
            notes: Some("#### Добавлено\n- Тест".to_owned()),
            no_compress: false,
            no_zip: false,
        })
        .unwrap();

        assert!(packaged.out_dir.is_absolute());
        let manifest: Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join(MANIFEST_FILE)).unwrap())
                .unwrap();
        assert_eq!(manifest["version"], "0.2.0");
        assert!(manifest["published_at"].as_str().unwrap().ends_with('Z'));
        let target = &manifest["targets"][DEFAULT_TARGET];
        assert_eq!(target["compression"], "zstd");
        assert_eq!(
            target["url"],
            "https://example.com/releases/v0.2.0/forma-veridica-x86_64-pc-windows-msvc.exe.zst"
        );
        assert!(!manifest.to_string().contains(".zip"));

        // Проверяем, что build_gh_release_args передаёт только имена файлов (без `#` из out_dir).
        let gh_args = build_gh_release_args(
            "v0.2.0",
            "o/r",
            "0123456789abcdef0123456789abcdef01234567",
            Path::new("/tmp/notes.md"),
            false,
            false,
            &packaged.files,
        )
        .unwrap();
        let after_sep: Vec<String> = gh_args
            .iter()
            .skip_while(|a| a.as_os_str() != "--")
            .skip(1)
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(after_sep.len(), 5);
        assert!(
            after_sep
                .iter()
                .all(|name| !name.contains('#') && !name.contains('/'))
        );

        let zip_name = "forma-veridica-v0.2.0-x86_64-pc-windows-msvc.zip";
        let mut archive =
            zip::ZipArchive::new(File::open(out_dir.join(zip_name)).unwrap()).unwrap();
        assert_eq!(archive.len(), 2);
        {
            let mut exe = archive.by_name("forma-veridica.exe").unwrap();
            assert!(exe.last_modified().unwrap().year() >= 1980);
            let mut got = Vec::new();
            exe.read_to_end(&mut got).unwrap();
            assert_eq!(got, bin_bytes);
        }
        {
            let mut lic = archive.by_name(LICENSE_FILE).unwrap();
            assert!(lic.last_modified().unwrap().year() >= 1980);
            let mut got = Vec::new();
            lic.read_to_end(&mut got).unwrap();
            assert_eq!(got, lic_bytes);
        }

        let sums = fs::read_to_string(out_dir.join(CHECKSUMS_FILE)).unwrap();
        let sum_names: Vec<&str> = sums
            .lines()
            .map(|l| l.split_once("  ").unwrap().1)
            .collect();
        assert_eq!(
            sum_names,
            vec![
                LICENSE_FILE,
                zip_name,
                "forma-veridica-x86_64-pc-windows-msvc.exe.zst",
                MANIFEST_FILE,
            ]
        );
        assert!(!sums.contains("unrelated.tmp"));
        assert_eq!(packaged.files.len(), 5);

        // Режим --no-compress --no-zip: удаляет парный .zst, относительный URL без base_url.
        package_release(&PackageOpts {
            binary: bin_path,
            target: DEFAULT_TARGET.to_owned(),
            version: parse_version("0.2.0").unwrap(),
            out_dir: out_dir.clone(),
            base_url: None,
            release_url: None,
            notes: None,
            no_compress: true,
            no_zip: true,
        })
        .unwrap();
        let raw_out = out_dir.join("forma-veridica-x86_64-pc-windows-msvc.exe");
        assert!(
            !out_dir
                .join("forma-veridica-x86_64-pc-windows-msvc.exe.zst")
                .exists()
        );
        assert!(raw_out.exists());
        let manifest2: Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join(MANIFEST_FILE)).unwrap())
                .unwrap();
        assert_eq!(manifest2["targets"][DEFAULT_TARGET]["compression"], "none");
        assert_eq!(
            manifest2["targets"][DEFAULT_TARGET]["url"],
            "forma-veridica-x86_64-pc-windows-msvc.exe"
        );
        assert!(manifest2.get("notes").is_none());
        assert!(manifest2.get("release_url").is_none());

        // Если --binary сам лежит в out_dir под именем парного файла, он не удаляется.
        package_release(&PackageOpts {
            binary: raw_out.clone(),
            target: DEFAULT_TARGET.to_owned(),
            version: parse_version("0.2.0").unwrap(),
            out_dir: out_dir.clone(),
            base_url: None,
            release_url: None,
            notes: None,
            no_compress: false,
            no_zip: true,
        })
        .unwrap();
        assert!(raw_out.exists());
        assert!(
            out_dir
                .join("forma-veridica-x86_64-pc-windows-msvc.exe.zst")
                .exists()
        );
    }

    #[test]
    fn gh_response_parsers_and_prerelease_detection() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        assert!(check_commit_response("o/r", sha, true, &format!("{sha}\n"), "").is_ok());
        let err_404 =
            check_commit_response("o/r", sha, false, "", "gh: Not Found (HTTP 404)").unwrap_err();
        assert!(err_404.contains("git push"));
        assert!(check_commit_response("o/r", sha, false, "", "HTTP 500").is_err());

        assert!(check_release_view_response("o/r", "v0.2.0", false, "release not found").is_ok());
        assert!(check_release_view_response("o/r", "v0.2.0", true, "").is_err());
        assert!(check_release_view_response("o/r", "v0.2.0", false, "HTTP 401").is_err());

        assert!(
            check_tag_ref_response(
                "o/r",
                "v0.2.0",
                false,
                "HTTP/2.0 404 Not Found\r\n\r\n{}",
                "HTTP 404"
            )
            .is_ok()
        );
        assert!(
            check_tag_ref_response(
                "o/r",
                "v0.2.0",
                true,
                "HTTP/2.0 200 OK\r\n\r\n[{\"ref\":\"refs/tags/v0.2.0-rc.1\"}]",
                "",
            )
            .is_ok()
        );
        assert!(
            check_tag_ref_response(
                "o/r",
                "v0.2.0",
                true,
                "HTTP/2.0 200 OK\n\n{\"ref\":\"refs/tags/v0.2.0\"}",
                "",
            )
            .is_err()
        );
        assert!(
            check_tag_ref_response(
                "o/r",
                "v0.2.0",
                true,
                "HTTP/2.0 200 OK\n\n[{\"ref\":\"refs/tags/v0.2.0\"},{\"ref\":\"refs/tags/v0.2.0-rc.1\"}]",
                "",
            )
            .is_err()
        );
        assert!(
            check_tag_ref_response(
                "o/r",
                "v0.2.0",
                false,
                "HTTP/2.0 500 Internal Server Error\r\n\r\n{}",
                "HTTP 500",
            )
            .is_err()
        );

        let rc = parse_version("0.2.0-rc.1").unwrap();
        let stable = parse_version("0.2.0").unwrap();
        assert!(!rc.pre.is_empty());
        assert!(stable.pre.is_empty());

        let args_rc = build_gh_release_args(
            "v0.2.0-rc.1",
            "o/r",
            sha,
            Path::new("notes.md"),
            false,
            !rc.pre.is_empty(),
            &[PathBuf::from("/dir/a.zst")],
        )
        .unwrap();
        assert!(args_rc.contains(&OsString::from("github.com/o/r")));
        assert!(args_rc.contains(&OsString::from("--prerelease")));
        assert!(!args_rc.contains(&OsString::from("--draft")));

        let args_stable = build_gh_release_args(
            "v0.2.0",
            "o/r",
            sha,
            Path::new("notes.md"),
            false,
            !stable.pre.is_empty(),
            &[PathBuf::from("/dir/a.zst")],
        )
        .unwrap();
        assert!(!args_stable.contains(&OsString::from("--prerelease")));
    }

    #[cfg(unix)]
    #[test]
    fn ensure_github_ready_works_with_mock_gh() {
        let tmp = tempfile::tempdir().unwrap();
        let mock = tmp.path().join("gh");
        let sha = "0123456789abcdef0123456789abcdef01234567";
        fs::write(
            &mock,
            format!(
                "#!/bin/sh\n\
                 case \"$*\" in\n\
                   'auth status --hostname github.com') exit 0 ;;\n\
                   'api --hostname github.com repos/o/r/commits/{sha} --jq .sha') printf '%s\\n' '{sha}'; exit 0 ;;\n\
                   'release view v0.2.0 --repo github.com/o/r') printf 'release not found\\n' >&2; exit 1 ;;\n\
                   'api --hostname github.com -i repos/o/r/git/ref/tags/v0.2.0') printf 'HTTP/2.0 200 OK\\r\\n\\r\\n[{{\"ref\":\"refs/tags/v0.2.0-rc.1\"}}]\\n'; exit 0 ;;\n\
                   *) printf 'unexpected: %s\\n' \"$*\" >&2; exit 99 ;;\n\
                 esac\n"
            ),
        )
        .unwrap();
        set_mode(&mock, 0o755).unwrap();
        ensure_github_ready(&mock, "o/r", "v0.2.0", sha).unwrap();
    }
}
