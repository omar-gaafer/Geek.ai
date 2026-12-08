"""Unit tests for src/attacks.py   (run: pytest -q)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from attacks import (combined_evasion, hex_ip, homograph, lengthen_subdomain,  # noqa: E402
                     register_com, remove_digits, remove_hyphens)
from feature_extractor import extract_features  # noqa: E402


def test_remove_hyphens_and_digits():
    assert remove_hyphens("secure-paypal-login.xyz") == "securepaypallogin.xyz"
    assert remove_digits("paypa1-login2024.top") == "paypa-login.top"
    assert remove_digits("123.example.com") == "123.example.com"      # label never emptied


def test_register_com():
    assert register_com("login-bank.xyz") == "login-bank.com"
    assert register_com("a.b.login-bank.co.uk") == "a.b.login-bank.com"
    assert register_com("my-bank-login.web.app") == "my-bank-login.com"   # leaves free hosting
    assert register_com("192.168.1.1") == "192.168.1.1"


def test_combined():
    assert combined_evasion("secure-pay1.xyz") == "securepay.com"


def test_obfuscations_change_features():
    assert lengthen_subdomain("bank.xyz") == "secure.account.bank.xyz"
    h = homograph("paypal.com")
    assert h.startswith("xn--") and h.endswith(".com")
    assert extract_features(h)["has_punycode"] == 1
    assert homograph("xn--80aaahorunoimsf3p.xn--p1ai") == "xn--80aaahorunoimsf3p.xn--p1ai"   # already punycode
    assert homograph("a" * 70 + ".com") == "a" * 70 + ".com"                                 # too long for IDNA
    ip = hex_ip("anything.com")
    assert ip.startswith("0x") and extract_features(ip)["is_ip"] == 1
