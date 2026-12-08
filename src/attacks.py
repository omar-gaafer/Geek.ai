"""
attacks.py
==========
Hostname transformations that simulate how an attacker changes a phishing domain to slip
past a lexical model. Used ONLY to test (and harden) the defensive model.

Each attack takes a normalised host (as returned by feature_extractor.get_host) and returns
the modified host.

Evasion (try to look legitimate):
    remove_hyphens      secure-paypal-login.xyz   -> securepaypallogin.xyz
    remove_digits       paypa1-login2024.top      -> paypa-login.top
    register_com        login-bank.xyz / x.web.app -> login-bank.com / x.com
    combined_evasion    all three above
    compromised_legit   phishing page placed on a hacked legitimate site (host = that site)

Obfuscation (classic tricks, often make the host look MORE suspicious):
    lengthen_subdomain  bank-login.xyz            -> secure.account.bank-login.xyz
    homograph           paypal.com                -> xn--pypal-4ve.com  (Cyrillic 'а')
    hex_ip              anything                  -> 0xc0a80a14  (IP written as one hex number)
"""
from __future__ import annotations

import re

import numpy as np

from feature_extractor import FREE_HOSTING_SUFFIXES, is_ip_address, registered_domain

_CYRILLIC = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с"}


def _on_free_hosting(host: str) -> bool:
    return any(host == s or host.endswith("." + s) for s in FREE_HOSTING_SUFFIXES)


def remove_hyphens(host: str) -> str:
    out = ".".join(p.replace("-", "") or p for p in host.split("."))
    return out


def remove_digits(host: str) -> str:
    if is_ip_address(host):
        return host
    return ".".join(re.sub(r"\d", "", p) or p for p in host.split("."))


def register_com(host: str) -> str:
    """Attacker buys a .com instead of a cheap TLD, or moves off a free platform to their own .com."""
    if is_ip_address(host):
        return host
    if _on_free_hosting(host):
        return host.split(".")[0] + ".com"
    rd = registered_domain(host)
    prefix = host[: len(host) - len(rd)]
    return prefix + rd.split(".")[0] + ".com"


def combined_evasion(host: str) -> str:
    return register_com(remove_digits(remove_hyphens(host)))


def lengthen_subdomain(host: str) -> str:
    return "secure.account." + host


def homograph(host: str) -> str:
    """Swap the first look-alike Latin letter of the main name for a Cyrillic one (IDN homograph)."""
    if is_ip_address(host):
        return host
    parts = host.split(".")
    i = max(0, len(parts) - 2)                     # the main name, e.g. 'paypal' in paypal.com
    if parts[i].startswith("xn--"):                # already punycode: nothing to swap
        return host
    for latin, cyr in _CYRILLIC.items():
        if latin in parts[i]:
            try:
                parts[i] = parts[i].replace(latin, cyr, 1).encode("idna").decode("ascii")
            except UnicodeError:                   # label too long / invalid for IDNA
                return host
            return ".".join(parts)
    return host


def hex_ip(host: str, rng: np.random.RandomState | None = None) -> str:
    rng = rng or np.random.RandomState(0)
    return "0x" + "".join(f"{int(b):02x}" for b in rng.randint(1, 255, size=4))


EVASION_ATTACKS = {
    "remove hyphens": remove_hyphens,
    "remove digits": remove_digits,
    "register .com": register_com,
    "all three combined": combined_evasion,
}
OBFUSCATION_ATTACKS = {
    "lengthen with subdomains": lengthen_subdomain,
    "IDN homograph (punycode)": homograph,
    "IP written in hex": hex_ip,
}
