"""
Unit Tests for File Validation Utility.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from utils.file_validation import (
    sanitize_filename, validate_apk_file,
    compute_file_hashes, ZIP_MAGIC_BYTES
)

def test_sanitize_filename():
    unsafe = "../../../malicious_payload;rm -rf;.apk"
    clean = sanitize_filename(unsafe)
    assert "/" not in clean
    assert "\\" not in clean
    assert ";" not in clean
    assert clean.endswith(".apk")

def test_validate_apk_file(tmp_path):
    # Test non-existent file
    valid, msg = validate_apk_file(tmp_path / "nonexistent.apk")
    assert not valid
    assert "does not exist" in msg

    # Test invalid extension
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("dummy")
    valid, msg = validate_apk_file(txt_file)
    assert not valid
    assert "Invalid file extension" in msg

    # Test invalid header
    corrupt_apk = tmp_path / "corrupt.apk"
    corrupt_apk.write_bytes(b"INVALID_HEADER_DATA")
    valid, msg = validate_apk_file(corrupt_apk)
    assert not valid
    assert "Invalid file header" in msg

    # Test valid zip/apk magic header
    valid_apk = tmp_path / "valid.apk"
    valid_apk.write_bytes(ZIP_MAGIC_BYTES + b"\x00" * 64)
    valid, msg = validate_apk_file(valid_apk)
    assert valid
    assert "passed successfully" in msg

def test_compute_file_hashes(tmp_path):
    test_file = tmp_path / "sample.bin"
    test_file.write_bytes(b"Sample Android APK Payload Data")
    hashes = compute_file_hashes(test_file)
    assert "md5" in hashes
    assert "sha1" in hashes
    assert "sha256" in hashes
    assert len(hashes["sha256"]) == 64
