from typing import Final

__all__ = ("INHERITED_VARIABLES",)

# what the CLI agents pass of the parent environment to their processes, each adds its own
INHERITED_VARIABLES: Final[tuple[str, ...]] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    # network reachability: proxies and trusted certificate authorities
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)
