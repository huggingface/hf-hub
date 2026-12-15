mod cli;
mod commands;
mod output;
mod progress;
mod util;

use std::io::IsTerminal;
use std::process::ExitCode;

use clap::Parser;
use cli::{Cli, Command};
use hf_hub::{HFClientBuilder, HFError};
use output::render;
use owo_colors::OwoColorize;
use tracing::{debug, info};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    let color = should_use_color(cli.no_color);
    let progress_disabled =
        cli.disable_progress_bars || progress::progress_disabled_by_env() || !std::io::stderr().is_terminal();
    let multi = if progress_disabled {
        None
    } else {
        Some(indicatif::MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::stderr_with_hz(10)))
    };
    init_logging(color, multi.as_ref());

    let mut builder = HFClientBuilder::new()
        .endpoint(util::config::resolve_endpoint(cli.endpoint))
        .cache_dir(util::config::resolve_cache_dir());
    if let Some(token) = util::config::resolve_token(cli.token) {
        debug!("using configured authentication token");
        builder = builder.token(token);
    }
    if let Some(user_agent) = util::config::resolve_user_agent() {
        builder = builder.user_agent(user_agent);
    }
    if let Command::Download(ref args) = cli.command
        && let Some(ref cache_dir) = args.cache_dir
    {
        builder = builder.cache_dir(cache_dir);
    }
    let client = match builder.build() {
        Ok(client) => {
            info!("HFClient client initialized");
            client
        },
        Err(e) => {
            print_hf_error(&e, color);
            return ExitCode::FAILURE;
        },
    };

    let result = match cli.command {
        Command::Auth(args) => commands::auth::execute(&client, args).await,
        Command::Buckets(args) => commands::buckets::execute(&client, args, multi.clone()).await,
        Command::Cache(args) => commands::cache::execute(&client, args).await,
        Command::Datasets(args) => commands::datasets::execute(&client, args).await,
        Command::Download(args) => commands::download::execute(&client, args, multi.clone()).await,
        Command::Models(args) => commands::models::execute(&client, args).await,
        Command::Repos(args) => commands::repos::execute(&client, args).await,
        Command::Spaces(args) => commands::spaces::execute(&client, args).await,
        Command::Upload(args) => commands::upload::execute(&client, args, multi.clone()).await,
        Command::Env(args) => commands::env::execute(args).await,
        Command::Version(args) => commands::version::execute(args).await,
    };

    match result {
        Ok(output) => {
            if let Err(e) = render(output) {
                eprintln!("Error: {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        },
        Err(e) => {
            print_anyhow_error(&e, color);
            ExitCode::FAILURE
        },
    }
}

fn should_use_color(no_color_flag: bool) -> bool {
    if no_color_flag {
        return false;
    }
    if std::env::var("NO_COLOR").is_ok() {
        return false;
    }
    if std::env::var("CLICOLOR_FORCE").is_ok_and(|v| v != "0") {
        return true;
    }
    std::io::stderr().is_terminal()
}

fn print_hf_error(err: &HFError, color: bool) {
    let message = format_hf_error(err);
    if color {
        eprintln!("{} {message}", "Error:".red().bold());
    } else {
        eprintln!("Error: {message}");
    }
}

fn print_anyhow_error(err: &anyhow::Error, color: bool) {
    let message = format_anyhow_error(err);

    if color {
        eprintln!("{} {message}", "Error:".red().bold());
    } else {
        eprintln!("Error: {message}");
    }

    if std::env::var("HF_DEBUG").is_ok() {
        for cause in err.chain().skip(1) {
            if color {
                eprintln!("  {} {cause}", "Caused by:".dimmed());
            } else {
                eprintln!("  Caused by: {cause}");
            }
        }
    } else if color {
        eprintln!("{}", "Set HF_DEBUG=1 for the full error trace.".dimmed());
    } else {
        eprintln!("Set HF_DEBUG=1 for the full error trace.");
    }
}

fn format_anyhow_error(err: &anyhow::Error) -> String {
    if let Some(hf_err) = err.downcast_ref::<HFError>() {
        return format_hf_error(hf_err);
    }

    for cause in err.chain() {
        if let Some(hf_err) = cause.downcast_ref::<HFError>() {
            return format_hf_error(hf_err);
        }
    }

    err.to_string()
}

fn format_hf_error(err: &HFError) -> String {
    match err {
        HFError::RepoNotFound { repo_id, .. } => {
            format!("Repository '{repo_id}' not found. If the repo is private, make sure you are authenticated.")
        },
        HFError::EntryNotFound { path, repo_id, .. } => {
            format!("File '{path}' not found in repository '{repo_id}'.")
        },
        HFError::RevisionNotFound { repo_id, revision, .. } => {
            format!("Revision '{revision}' not found in repository '{repo_id}'.")
        },
        HFError::AuthRequired { .. } => {
            "Not authenticated. Run `hfrs auth login` or set the HF_TOKEN environment variable.".to_string()
        },
        HFError::BucketNotFound { bucket_id, .. } => {
            format!("Bucket '{bucket_id}' not found. If the bucket is private, make sure you are authenticated.")
        },
        HFError::Forbidden { context } => {
            if let Some(msg) = context.server_message.as_deref() {
                format!("Permission denied: {msg}")
            } else {
                "Permission denied. Check that your token has the required scopes for this operation.".to_string()
            }
        },
        HFError::Conflict { context } => {
            if context.body.contains("already exists") {
                "Resource already exists. Use --exist-ok to skip this error.".to_string()
            } else if let Some(msg) = context.server_message.as_deref() {
                format!("Conflict: {msg}")
            } else {
                format!("Conflict: {}", context.body)
            }
        },
        HFError::RateLimited { retry_after, .. } => match retry_after {
            Some(d) => format!("Rate limited. Retry in {}s.", d.as_secs()),
            None => "Rate limited. Please wait a moment and try again.".to_string(),
        },
        HFError::Http { context } => {
            let status = context.status;
            match status.as_u16() {
                401 => {
                    let mut msg = "Invalid or expired token.".to_string();
                    if std::env::var("HF_TOKEN").is_ok() {
                        msg.push_str(" Note: HF_TOKEN environment variable takes precedence over `hfrs auth login`.");
                    }
                    msg
                },
                404 => format!("Not found: {}", context.url),
                500..=599 => {
                    let mut msg = format!(
                        "Server error ({status}). The Hugging Face Hub may be experiencing issues. Try again later."
                    );
                    if let Some(rid) = context.request_id.as_deref() {
                        msg.push_str(&format!(" (request_id={rid})"));
                    }
                    msg
                },
                _ => {
                    if let Some(server_msg) = context.server_message.as_deref() {
                        return server_msg.to_string();
                    }
                    if context.body.is_empty() {
                        format!("{status} {}", context.url)
                    } else {
                        format!("{status}: {}", context.body)
                    }
                },
            }
        },
        HFError::LocalEntryNotFound { path } => {
            format!("File not found in local cache: {path}. Try downloading it first.")
        },
        HFError::CacheNotEnabled => {
            "Cache is not enabled. Use --local-dir to specify a download directory.".to_string()
        },
        HFError::CacheNotFound { cache_dir } => format!("Cache directory not found: {}", cache_dir.display()),
        HFError::CacheLockTimeout { path } => {
            format!("Cache lock timed out: {}. Another process may be using this file.", path.display())
        },
        HFError::Request { source, .. } => {
            if source.is_connect() {
                "Connection failed. Check your internet connection.".to_string()
            } else if source.is_timeout() {
                "Request timed out. The server may be slow or unreachable.".to_string()
            } else {
                format!("Network error: {source}")
            }
        },
        HFError::Io(e) => {
            format!("I/O error: {e}")
        },
        HFError::Json(e) => {
            format!("Failed to parse response: {e}")
        },
        HFError::Url(e) => {
            format!("Invalid URL: {e}")
        },
        HFError::InvalidParameter(msg) => msg.clone(),
        HFError::DiffParse(e) => {
            format!("Failed to parse diff: {e}")
        },
        HFError::Other(msg) => msg.clone(),
        _ => err.to_string(),
    }
}

const XET_CRATES: &[&str] = &["hf_xet", "xet_client", "xet_core_structures", "xet_data", "xet_runtime"];

fn init_logging(color: bool, multi: Option<&indicatif::MultiProgress>) {
    let mut filter_str = if let Ok(level) = std::env::var("HF_LOG_LEVEL") {
        level
    } else if std::env::var("HF_DEBUG").is_ok() {
        "debug,h2=off,hyper_util=off,hyper=off".to_string()
    } else {
        "warn".to_string()
    };

    if let Ok(xet_level) = std::env::var("HF_XET_LOG_LEVEL") {
        for crate_name in XET_CRATES {
            filter_str.push_str(&format!(",{crate_name}={xet_level}"));
        }
    }

    let filter = EnvFilter::try_new(&filter_str).unwrap_or_else(|_| {
        eprintln!("Warning: invalid log filter '{filter_str}'. Valid levels: error, warn, info, debug, trace");
        EnvFilter::new("off")
    });

    if let Some(multi) = multi {
        let writer = progress::MultiProgressWriter::new(multi.clone());
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .with_ansi(color)
            .with_writer(move || writer.clone())
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .with_ansi(color)
            .with_writer(std::io::stderr)
            .init();
    }
}
