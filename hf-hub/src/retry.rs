use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reqwest::{Error as ReqwestError, Response, StatusCode};
use tokio_retry::strategy::{ExponentialBackoff, jitter};
use tracing::{debug, error, warn};

use crate::error::{HFError, HFResult, parse_rate_limit_wait, parse_retry_after};

pub(crate) const DEFAULT_MAX_ATTEMPTS: usize = 5;
pub(crate) const DEFAULT_BASE_DELAY: Duration = Duration::from_millis(100);
/// Cap on a server-requested `Retry-After` wait, so one response can't stall a call for minutes.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy)]
pub(crate) struct RetryConfig {
    pub max_attempts: usize,
    pub base_delay: Duration,
    /// Cap on each backoff delay before jitter; uncapped when `None`.
    pub max_delay: Option<Duration>,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: DEFAULT_MAX_ATTEMPTS,
            base_delay: DEFAULT_BASE_DELAY,
            max_delay: None,
        }
    }
}

fn is_transient_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn is_transient_reqwest_error(err: &ReqwestError) -> bool {
    // The wasm reqwest backend exposes no `is_connect`/`is_body`/`is_decode`/
    // `is_redirect` and no `hyper::Error` source, so wasm retries only on
    // timeout — strictly less generous than native.
    if err.is_timeout() {
        return true;
    }
    if err.is_builder() || err.is_status() {
        return false;
    }
    #[cfg(target_family = "wasm")]
    {
        false
    }
    #[cfg(not(target_family = "wasm"))]
    {
        if err.is_connect() {
            return true;
        }
        if err.is_body() || err.is_decode() || err.is_redirect() {
            return false;
        }
        if err.is_request()
            && let Some(hyper_err) = find_source::<hyper::Error>(err)
            && (hyper_err.is_incomplete_message()
                || hyper_err.is_canceled()
                || find_source::<std::io::Error>(hyper_err).is_some())
        {
            return true;
        }
        false
    }
}

/// Whether an error raised while reading a response body is the connection
/// dropping or timing out mid-transfer, so resuming the download may succeed.
/// Any `hyper::Error` behind a body/decode error is a transport failure, which
/// also covers HTTP/2 stream resets (`RST_STREAM`/`GOAWAY`); decode errors
/// without one, such as malformed JSON, are not. Failures before a response
/// arrives are not body errors: [`retry`] already handled those.
fn is_transient_body_error(err: &ReqwestError) -> bool {
    #[cfg(target_family = "wasm")]
    {
        let _ = err;
        false
    }
    #[cfg(not(target_family = "wasm"))]
    {
        (err.is_body() || err.is_decode()) && (err.is_timeout() || find_source::<hyper::Error>(err).is_some())
    }
}

fn find_source<T: std::error::Error + 'static>(err: &dyn std::error::Error) -> Option<&T> {
    let mut source = err.source();
    while let Some(e) = source {
        if let Some(t) = e.downcast_ref::<T>() {
            return Some(t);
        }
        source = e.source();
    }
    None
}

fn err_url(err: &ReqwestError) -> String {
    err.url().map(|u| u.to_string()).unwrap_or_else(|| "<unknown url>".to_string())
}

fn is_transient(result: &Result<Response, ReqwestError>) -> bool {
    match result {
        Ok(resp) => is_transient_status(resp.status()),
        Err(e) => is_transient_reqwest_error(e),
    }
}

/// The uncapped wait a 429/503 response asks for. On a 429 an exhausted Hub `RateLimit` quota
/// takes precedence over `Retry-After`.
fn requested_wait(resp: &Response) -> Option<Duration> {
    match resp.status() {
        StatusCode::TOO_MANY_REQUESTS => parse_rate_limit_wait(resp.headers()),
        StatusCode::SERVICE_UNAVAILABLE => parse_retry_after(resp.headers()),
        _ => None,
    }
}

/// How long to sleep before the next attempt: the backoff `delay`, raised to the server-requested
/// wait capped at [`MAX_RETRY_AFTER`]. `None` when the requested wait is longer than the
/// `remaining_delays` could cover at that cap, since the remaining attempts would fail anyway.
fn wait_before_retry(delay: Duration, requested: Option<Duration>, remaining_delays: usize) -> Option<Duration> {
    let Some(requested) = requested else {
        return Some(delay);
    };
    let budget = MAX_RETRY_AFTER.checked_mul(u32::try_from(remaining_delays).unwrap_or(u32::MAX));
    if budget.is_some_and(|budget| requested > budget) {
        return None;
    }
    Some(delay.max(requested.min(MAX_RETRY_AFTER)))
}

#[cfg(not(target_family = "wasm"))]
async fn sleep(duration: Duration) {
    tokio::time::sleep(duration).await;
}

#[cfg(target_family = "wasm")]
async fn sleep(duration: Duration) {
    gloo_timers::future::sleep(duration.min(Duration::from_millis(u32::MAX.into()))).await;
}

fn log_attempt(attempt: usize, transient: bool, result: &Result<Response, ReqwestError>) {
    match (transient, result) {
        (true, Ok(resp)) => {
            debug!(attempt, url = %resp.url(), status = %resp.status(), "retrying request");
        },
        (true, Err(e)) => {
            debug!(attempt, url = %err_url(e), error = %e, "retrying request");
        },
        (false, Ok(resp)) => {
            debug!(attempt, url = %resp.url(), status = %resp.status(), "request succeeded");
        },
        (false, Err(_)) => {},
    }
}

fn log_exhausted(max_attempts: usize, result: &Result<Response, ReqwestError>) {
    let url = match result {
        Ok(resp) => resp.url().to_string(),
        Err(e) => err_url(e),
    };
    error!(url = %url, max_attempts, "retry exhausted");
}

type RetryDelays = std::iter::Take<std::iter::Map<ExponentialBackoff, fn(Duration) -> Duration>>;

/// Delay iterator used between retry attempts.
///
/// Yields at most `config.max_attempts` durations. With `base_delay = B` and `max_attempts = N`
/// the pre-jitter schedule is `2B, 4B, 8B, ..., 2^N * B`; `jitter` multiplies each by a random
/// factor in `[0, 1)`, so the total sleep budget is bounded above by `B * (2^(N+1) - 2)`.
/// `max_delay` caps each pre-jitter delay.
fn delay_strategy(config: &RetryConfig) -> RetryDelays {
    let base_ms = config.base_delay.as_millis().min(u64::MAX as u128) as u64;
    let backoff = ExponentialBackoff::from_millis(2).factor(base_ms);
    match config.max_delay {
        Some(max_delay) => backoff.max_delay(max_delay),
        None => backoff,
    }
    .map(jitter as fn(Duration) -> Duration)
    .take(config.max_attempts)
}

/// Retry the provided async request factory using the given config.
/// On each attempt the closure is invoked to build a fresh `send()` future.
/// Between attempts it waits the backoff delay, or longer when a 429/503
/// carries a `RateLimit` reset or `Retry-After` (see [`wait_before_retry`]).
/// Returns the final `Response` (including non-retryable error statuses) or
/// a final transport error.
pub(crate) async fn retry<F, Fut>(config: &RetryConfig, mut f: F) -> Result<Response, ReqwestError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<Response, ReqwestError>>,
{
    let mut delays = delay_strategy(config);

    let mut attempt = 0usize;
    loop {
        let result = f().await;
        let transient = is_transient(&result);
        log_attempt(attempt, transient, &result);

        if !transient {
            return result;
        }

        let Some(delay) = delays.next() else {
            log_exhausted(config.max_attempts, &result);
            return result;
        };
        let requested = result.as_ref().ok().and_then(requested_wait);
        let remaining_delays = config.max_attempts.saturating_sub(attempt);
        let wait = wait_before_retry(delay, requested, remaining_delays);
        if let (Ok(resp), Some(requested)) = (&result, requested) {
            match wait {
                None => {
                    warn!(
                        url = %resp.url(),
                        status = %resp.status(),
                        wait_secs = requested.as_secs(),
                        remaining_delays,
                        "server-requested wait exceeds retry budget, giving up"
                    );
                    return result;
                },
                Some(_) if requested > delay => {
                    warn!(
                        url = %resp.url(),
                        status = %resp.status(),
                        wait_secs = requested.as_secs(),
                        "waiting for server-requested delay before retrying"
                    );
                },
                Some(_) => {},
            }
        }
        sleep(wait.unwrap_or(delay)).await;

        attempt += 1;
    }
}

/// Backoff for resuming a download whose response body was cut off mid-transfer.
/// Mirrors `huggingface_hub`'s `http_get`: the backoff starts over whenever the
/// download received new bytes, so only consecutive failures without progress
/// exhaust it.
pub(crate) struct ResumeBudget {
    config: RetryConfig,
    delays: RetryDelays,
    resumed_from: u64,
}

impl ResumeBudget {
    pub(crate) fn new(config: &RetryConfig, bytes_received: u64) -> Self {
        Self {
            config: *config,
            delays: delay_strategy(config),
            resumed_from: bytes_received,
        }
    }

    /// Waits out the next backoff delay when `err` is a transient body error with retries left,
    /// otherwise returns `err`.
    pub(crate) async fn wait_to_resume(&mut self, err: HFError, bytes_received: u64) -> HFResult<()> {
        let (source, url) = match err {
            HFError::Request { source, url } if is_transient_body_error(&source) => (source, url),
            err => return Err(err),
        };
        let url_str = url.as_deref().unwrap_or("<unknown url>");
        if bytes_received > self.resumed_from {
            self.delays = delay_strategy(&self.config);
            self.resumed_from = bytes_received;
        }
        let Some(delay) = self.delays.next() else {
            error!(url = %url_str, max_attempts = self.config.max_attempts, bytes_received, error = %source, "download interrupted, max retries exceeded");
            return Err(HFError::Request { source, url });
        };
        warn!(url = %url_str, bytes_received, error = %source, "download interrupted, resuming");
        sleep(delay).await;
        Ok(())
    }
}

/// Runs `attempt`, running it again when its response body is cut off
/// mid-transfer so it can resume from the `bytes_received` it recorded.
/// Each attempt sends its request through [`retry`] on its own.
pub(crate) async fn resume_on_body_error<T, F, Fut>(
    config: &RetryConfig,
    bytes_received: &AtomicU64,
    mut attempt: F,
) -> HFResult<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = HFResult<T>>,
{
    let mut budget = ResumeBudget::new(config, bytes_received.load(Ordering::Relaxed));
    loop {
        match attempt().await {
            Err(err) => budget.wait_to_resume(err, bytes_received.load(Ordering::Relaxed)).await?,
            ok => return ok,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use reqwest::StatusCode;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[test]
    fn status_classification() {
        for s in [
            StatusCode::REQUEST_TIMEOUT,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::BAD_GATEWAY,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::GATEWAY_TIMEOUT,
        ] {
            assert!(is_transient_status(s), "{s} should be transient");
        }

        for s in [
            StatusCode::OK,
            StatusCode::CREATED,
            StatusCode::MOVED_PERMANENTLY,
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
            StatusCode::NOT_FOUND,
            StatusCode::CONFLICT,
            StatusCode::NOT_IMPLEMENTED,
        ] {
            assert!(!is_transient_status(s), "{s} should be fatal");
        }
    }

    #[tokio::test]
    async fn connect_error_is_transient() {
        let err = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get("http://127.0.0.1:1")
            .send()
            .await
            .unwrap_err();
        assert!(err.is_connect(), "expected connect error, got {err:?}");
        assert!(is_transient_reqwest_error(&err));
    }

    #[tokio::test]
    async fn builder_error_is_fatal() {
        let err = reqwest::Client::new().get("not-a-url").send().await.unwrap_err();
        assert!(err.is_builder(), "expected builder error, got {err:?}");
        assert!(!is_transient_reqwest_error(&err));
    }

    #[tokio::test]
    async fn timeout_before_response_is_not_transient_body_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let err = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(50))
            .build()
            .unwrap()
            .get(url)
            .send()
            .await
            .unwrap_err();
        assert!(err.is_timeout(), "expected timeout, got {err:?}");
        assert!(!is_transient_body_error(&err));
        drop(listener);
    }

    #[tokio::test]
    async fn json_decode_error_is_not_transient_body_error() {
        let err = response(200, None).json::<serde_json::Value>().await.unwrap_err();
        assert!(err.is_decode(), "expected decode error, got {err:?}");
        assert!(!is_transient_body_error(&err));
    }

    /// Regression: confirm the backoff schedule is `base_delay * 2^n`, not `base_delay^n`.
    /// With max_attempts=4 and base_delay=10ms, the pre-jitter schedule is
    /// 20 + 40 + 80 + 160 = 300ms; jitter only shortens delays, so the total must stay
    /// well under that. A buggy `ExponentialBackoff::from_millis(10)` would yield
    /// 10 + 100 + 1000 + 10000 = 11110ms.
    #[test]
    fn retry_delay_budget_is_bounded() {
        let config = RetryConfig {
            max_attempts: 4,
            base_delay: Duration::from_millis(10),
            max_delay: None,
        };
        let total: Duration = delay_strategy(&config).sum();
        assert!(total < Duration::from_millis(500), "total sleep budget {total:?} exceeds 500ms");
    }

    #[test]
    fn retry_delays_are_capped_at_max_delay() {
        let config = RetryConfig {
            max_attempts: 8,
            base_delay: Duration::from_secs(1),
            max_delay: Some(Duration::from_secs(8)),
        };
        assert!(delay_strategy(&config).all(|delay| delay <= Duration::from_secs(8)));
    }

    fn response(status: u16, retry_after: Option<&str>) -> Response {
        response_with_headers(status, retry_after, None)
    }

    fn response_with_headers(status: u16, retry_after: Option<&str>, rate_limit: Option<&str>) -> Response {
        let mut builder = http::Response::builder().status(status);
        if let Some(value) = retry_after {
            builder = builder.header(reqwest::header::RETRY_AFTER, value);
        }
        if let Some(value) = rate_limit {
            builder = builder.header("RateLimit", value);
        }
        Response::from(builder.body("").unwrap())
    }

    #[test]
    fn rate_limit_reset_used_on_429() {
        let exhausted = Some("\"api\";r=0;t=55");
        assert_eq!(requested_wait(&response_with_headers(429, None, exhausted)), Some(Duration::from_secs(55)));
        assert_eq!(requested_wait(&response_with_headers(429, Some("3"), exhausted)), Some(Duration::from_secs(55)));
        assert_eq!(requested_wait(&response_with_headers(503, None, exhausted)), None);
    }

    #[test]
    fn rate_limit_falls_back_to_retry_after() {
        let remaining = Some("\"api\";r=5;t=55");
        assert_eq!(requested_wait(&response_with_headers(429, Some("3"), remaining)), Some(Duration::from_secs(3)));
        assert_eq!(
            requested_wait(&response_with_headers(429, Some("3"), Some("garbage"))),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            requested_wait(&response_with_headers(429, Some("3"), Some("\"api\";r=0"))),
            Some(Duration::from_secs(3))
        );
    }

    #[test]
    fn retry_after_applies_to_429_and_503_only() {
        assert_eq!(requested_wait(&response(429, Some("3"))), Some(Duration::from_secs(3)));
        assert_eq!(requested_wait(&response(503, Some("3"))), Some(Duration::from_secs(3)));
        assert_eq!(requested_wait(&response(500, Some("3"))), None);
        assert_eq!(requested_wait(&response(429, None)), None);
    }

    #[test]
    fn wait_before_retry_uses_longer_of_backoff_and_requested() {
        let delay = Duration::from_millis(200);
        assert_eq!(wait_before_retry(delay, None, 3), Some(delay));
        assert_eq!(wait_before_retry(delay, Some(Duration::from_millis(50)), 3), Some(delay));
        assert_eq!(wait_before_retry(delay, Some(Duration::from_secs(3)), 3), Some(Duration::from_secs(3)));
    }

    #[test]
    fn wait_before_retry_is_capped() {
        let delay = Duration::from_millis(200);
        assert_eq!(wait_before_retry(delay, Some(MAX_RETRY_AFTER * 3), 3), Some(MAX_RETRY_AFTER));
    }

    #[test]
    fn wait_before_retry_gives_up_beyond_budget() {
        let delay = Duration::from_millis(200);
        let over_budget = MAX_RETRY_AFTER * 3 + Duration::from_secs(1);
        assert_eq!(wait_before_retry(delay, Some(over_budget), 3), None);
        assert_eq!(wait_before_retry(delay, Some(Duration::from_secs(61)), 1), None);
    }

    /// Serves `first_reply` to the first request and `200 OK` afterwards; returns the URL and a
    /// counter of requests served.
    async fn serve_then_ok(first_reply: &'static str) -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let served = requests.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf).await;
                let reply = if served.fetch_add(1, Ordering::SeqCst) == 0 {
                    first_reply
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                };
                let _ = socket.write_all(reply.as_bytes()).await;
            }
        });
        (url, requests)
    }

    #[tokio::test]
    async fn retry_waits_for_retry_after() {
        let (url, requests) = serve_then_ok(
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let config = RetryConfig {
            max_attempts: 3,
            base_delay: Duration::from_millis(1),
            max_delay: None,
        };
        let started = std::time::Instant::now();
        let response = retry(&config, || client.get(&url).send()).await.unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        assert!(started.elapsed() >= Duration::from_secs(1), "retried before Retry-After elapsed");
    }

    #[tokio::test]
    async fn retry_gives_up_when_retry_after_exceeds_budget() {
        let (url, requests) = serve_then_ok(
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3600\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )
        .await;
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let config = RetryConfig {
            max_attempts: 3,
            base_delay: Duration::from_millis(1),
            max_delay: None,
        };
        let response = retry(&config, || client.get(&url).send()).await.unwrap();

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(requests.load(Ordering::SeqCst), 1);
    }
}
